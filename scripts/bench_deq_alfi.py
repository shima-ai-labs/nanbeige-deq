#!/usr/bin/env python3
"""1:1 port of shima-ai-labs/nanbeige-loopkv/scripts/bench_patched.py for Nanbeige-DEQ (v12 / v14) & Stock Base.

Mirrors alfi's exact prompts, seeds, XML/JSON parsers, RULER tasks/lengths/trials, and AIME datasets/scoring,
while running on a fast, 128K-safe exact-BF16 chunked-prefill engine (no 11.2 GB dead RoPE buffers, zero
transformers/sentencepiece protobuf crashes, native enable_gqa=True SDPA).

Suites (default: schema,ruler — add aime_2024,aime_2025,aime_2026 as needed):
  schema  : 50 JSON exact-3-key + 50 XML tool-call validity (greedy, think=OFF)
  ruler   : 32K / 64K / 128K multi_needle + var_tracking + frequent_key (greedy, think=OFF)
  aime_2024 / aime_2025 / aime_2026 : pass@1, thinking, temp 0.6 top_p 0.95

Results are saved incrementally to --out JSON (resume-safe, skips completed suites).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import struct
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

_flash_attn_kv = None
for _fa_mod in ("flash_attn", "vllm.vllm_flash_attn", "vllm.vllm_flash_attn.flash_attn_interface"):
    try:
        _flash_attn_kv = getattr(__import__(_fa_mod, fromlist=["flash_attn_with_kvcache"]), "flash_attn_with_kvcache")
        break
    except Exception:
        pass


_ST_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}


class FastNanbeigeTok:
    """Exact Nanbeige4.3 chat template via tokenizers (avoids transformers/sentencepiece protobuf crashes)."""

    SYS_PROMPT = "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。"

    def __init__(self, model_dir: Path):
        self._tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.eos_token_id = int(self._tok.token_to_id("<|im_end|>"))

    def encode_ids(self, text: str) -> List[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def format_chat_ids(self, prompt: str, enable_thinking: bool = False) -> List[int]:
        tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        s = (
            f"<|im_start|>system\n{self.SYS_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n{tail}"
        )
        return self.encode_ids(s)


class _FusedLayer:
    __slots__ = ("ln1_w", "ln2_w", "qkv_w", "o_w", "gu_w", "down_w")

    def __init__(self) -> None:
        self.ln1_w: torch.Tensor
        self.ln2_w: torch.Tensor
        self.qkv_w: torch.Tensor
        self.o_w: torch.Tensor
        self.gu_w: torch.Tensor
        self.down_w: torch.Tensor


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return q * cos + q_rot * sin, k * cos + k_rot * sin


def _sample_next(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    generators: Optional[List[torch.Generator]] = None,
) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    lg = logits.float() / temperature
    probs = torch.softmax(lg, dim=-1)
    sp, si = torch.sort(probs, descending=True, dim=-1)
    cum = torch.cumsum(sp, dim=-1)
    sp = sp.masked_fill(cum - sp > top_p, 0.0)
    sp = sp / sp.sum(dim=-1, keepdim=True)
    if generators is None:
        idx = torch.multinomial(sp, 1)
        return si.gather(-1, idx)
    outs = []
    for b, g in enumerate(generators):
        idx = torch.multinomial(sp[b : b + 1], 1, generator=g)
        outs.append(si[b : b + 1].gather(-1, idx))
    return torch.cat(outs, dim=0)


class DEQBenchEngine:
    """Exact-BF16 128K-safe chunked-prefill engine for Nanbeige-DEQ (22-KV) or Stock Base (44-KV)."""

    def __init__(self, model_dir: Path, is_deq: bool = True, device: str = "cuda", use_flash_attn: bool = True) -> None:
        self.device = torch.device(device)
        self.is_deq = is_deq
        self.use_flash_attn = bool(use_flash_attn and _flash_attn_kv is not None and self.device.type == "cuda")
        self.tok = FastNanbeigeTok(model_dir)
        raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.cfg = SimpleNamespace(**raw_cfg)

        self.n_layers = int(self.cfg.num_hidden_layers)
        self.d = int(self.cfg.hidden_size)
        self.n_heads = int(self.cfg.num_attention_heads)
        self.n_kv_heads = int(self.cfg.num_key_value_heads)
        self.n_kv_groups = self.n_heads // self.n_kv_heads
        self.head_dim = int(self.cfg.head_dim)
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.eps = float(self.cfg.rms_norm_eps)
        self.rope_theta = float(self.cfg.rope_theta)
        self.num_loops = int(getattr(self.cfg, "num_loops", 2))

        # Index all safetensors shard locations (supports single-file or sharded checkpoints)
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            shards = sorted(set(idx.values()))
        else:
            shards = ["model.safetensors"]

        locs: Dict[str, Tuple[Path, int, List[int], torch.dtype]] = {}
        for shard in shards:
            spath = model_dir / shard
            with open(spath, "rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
                data_base = 8 + hdr_len
                for k, meta in hdr.items():
                    if k == "__metadata__":
                        continue
                    off0, _ = meta["data_offsets"]
                    locs[k] = (spath, data_base + off0, meta["shape"], _ST_DTYPES[meta["dtype"]])

        def _read_gpu(key: str) -> torch.Tensor:
            spath, off, shape, dt = locs[key]
            n_el = 1
            for s in shape:
                n_el *= s
            n_bytes = n_el * torch.empty((), dtype=dt).element_size()
            with open(spath, "rb") as fh:
                fh.seek(off)
                raw = bytearray(n_bytes)
                fh.readinto(raw)
            t = torch.frombuffer(raw, dtype=dt).view(shape).to(device=self.device, dtype=torch.bfloat16)
            del raw
            return t

        self.embed_w = _read_gpu("model.embed_tokens.weight")
        self.lm_head_w = _read_gpu("lm_head.weight")
        self.norm_w = _read_gpu("model.norm.weight")

        self.layers: List[_FusedLayer] = []
        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            fl = _FusedLayer()
            fl.ln1_w = _read_gpu(f"{p}.input_layernorm.weight")
            fl.ln2_w = _read_gpu(f"{p}.post_attention_layernorm.weight")
            q_w = _read_gpu(f"{p}.self_attn.q_proj.weight")
            k_w = _read_gpu(f"{p}.self_attn.k_proj.weight")
            v_w = _read_gpu(f"{p}.self_attn.v_proj.weight")
            fl.qkv_w = torch.cat([q_w, k_w, v_w], dim=0).contiguous()
            del q_w, k_w, v_w
            fl.o_w = _read_gpu(f"{p}.self_attn.o_proj.weight")
            g_w = _read_gpu(f"{p}.mlp.gate_proj.weight")
            u_w = _read_gpu(f"{p}.mlp.up_proj.weight")
            fl.gu_w = torch.cat([g_w, u_w], dim=0).contiguous()
            del g_w, u_w
            fl.down_w = _read_gpu(f"{p}.mlp.down_proj.weight")
            self.layers.append(fl)

        self.u_proj: Optional[nn.Module] = None
        self.init_proj: Optional[nn.Module] = None
        self.beta_bf16: Optional[torch.Tensor] = None
        self.one_minus_beta_bf16: Optional[torch.Tensor] = None
        self.kv_commit_loop = 1
        if is_deq:
            deq_cfg_p = model_dir / "deq_config.json"
            deq_cfg = json.loads(deq_cfg_p.read_text(encoding="utf-8")) if deq_cfg_p.exists() else {}
            self.kv_commit_loop = int(deq_cfg.get("kv_commit_loop", 1))
            extras = torch.load(model_dir / "deq_extras.pt", map_location="cpu", weights_only=False)
            self.u_proj = nn.Linear(self.d, self.d, bias=False)
            self.u_proj.load_state_dict(extras["u_proj"])
            self.u_proj = self.u_proj.to(device=self.device, dtype=torch.float32).eval()
            if extras.get("init_proj") is not None:
                self.init_proj = nn.Linear(self.d, self.d, bias=False)
                self.init_proj.load_state_dict(extras["init_proj"])
                self.init_proj = self.init_proj.to(device=self.device, dtype=torch.float32).eval()
            beta = torch.sigmoid(extras["beta_logit"].to(self.device, torch.float32)).to(torch.bfloat16).view(1, 1, -1)
            self.beta_bf16 = beta
            self.one_minus_beta_bf16 = (1.0 - beta).to(torch.bfloat16)

        # Precompute inv_freq (dynamic RoPE cache grows on demand)
        self.inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=self.device).float() / self.head_dim)
        )
        self._rope_len = 0
        self.cos_tab: Optional[torch.Tensor] = None
        self.sin_tab: Optional[torch.Tensor] = None
        self._ensure_rope(4096)

        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            alloc_gb = torch.cuda.memory_allocated(self.device) / (1024**3)
            print(
                f"[load] {model_dir.name} ({'DEQ-22KV' if is_deq else 'BASE-44KV'}) exact BF16 ready! "
                f"alloc={alloc_gb:.2f} GiB | kv_commit_loop={self.kv_commit_loop} "
                f"| attn={'flash_kv' if self.use_flash_attn else 'sdpa_gqa'}",
                flush=True,
            )

    def _ensure_rope(self, need_len: int) -> None:
        if need_len <= self._rope_len:
            return
        new_len = max(need_len, self._rope_len * 2, 4096)
        t_pos = torch.arange(new_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t_pos, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_tab = emb.cos().to(torch.bfloat16).contiguous()
        self.sin_tab = emb.sin().to(torch.bfloat16).contiguous()
        self._rope_len = new_len

    def _run_22l_chunk(
        self,
        h: torch.Tensor,
        s: int,
        e: int,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        kv_offset: int,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        c_len = e - s
        cos = self.cos_tab[s:e].view(1, 1, c_len, self.head_dim)
        sin = self.sin_tab[s:e].view(1, 1, c_len, self.head_dim)
        use_causal = (s == 0) and (c_len > 1)
        for i, layer in enumerate(self.layers):
            residual = h
            hn = F.rms_norm(h, (self.d,), layer.ln1_w, self.eps)
            qkv = F.linear(hn, layer.qkv_w)
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q.view(1, c_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(1, c_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(1, c_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = _apply_rope(q, k, cos, sin)
            slot = kv_offset + i
            k_buf[slot, :, :, s:e, :].copy_(k)
            v_buf[slot, :, :, s:e, :].copy_(v)
            k_all = k_buf[slot, :, :, :e, :]
            v_all = v_buf[slot, :, :, :e, :]
            if use_causal:
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True, enable_gqa=True)
            elif c_len == 1:
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, enable_gqa=True)
            else:
                out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=False, enable_gqa=True)
            out = out.transpose(1, 2).contiguous().view(1, c_len, self.q_dim)
            h = residual + F.linear(out, layer.o_w)
            hn2 = F.rms_norm(h, (self.d,), layer.ln2_w, self.eps)
            gu = F.linear(hn2, layer.gu_w)
            g, u = gu.chunk(2, dim=-1)
            h = h + F.linear(F.silu(g) * u, layer.down_w)
        return h

    @torch.inference_mode()
    def generate_chat(
        self,
        user_prompt: str,
        enable_thinking: bool,
        max_new: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        K_max: int = 2,
        exit_conf: float = 0.95,
        prefill_chunk: int = 1024,
    ) -> Tuple[str, int, float, dict]:
        prompt_ids = self.tok.format_chat_ids(user_prompt, enable_thinking=enable_thinking)
        T = len(prompt_ids)
        total_cap = T + max_new + 1
        self._ensure_rope(total_cap)

        n_kv_slots = self.n_layers if self.is_deq else (self.n_layers * self.num_loops)
        k_buf = torch.empty((n_kv_slots, 1, self.n_kv_heads, total_cap, self.head_dim), dtype=torch.bfloat16, device=self.device)
        v_buf = torch.empty((n_kv_slots, 1, self.n_kv_heads, total_cap, self.head_dim), dtype=torch.bfloat16, device=self.device)

        ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        t0 = time.perf_counter()

        # Chunked prefill (22-KV DEQ or 44-KV Base)
        last_h: Optional[torch.Tensor] = None
        for s in range(0, T, prefill_chunk):
            e = min(T, s + prefill_chunk)
            c_len = e - s
            mask = None
            if s > 0 and c_len > 1:
                mask = torch.ones((1, 1, c_len, e), dtype=torch.bool, device=self.device)
                mask[..., s:] = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=self.device))
            x_c = F.embedding(ids_t[:, s:e], self.embed_w)
            if not self.is_deq:
                h = F.rms_norm(self._run_22l_chunk(x_c, s, e, k_buf, v_buf, 0, mask), (self.d,), self.norm_w, self.eps)
                h = F.rms_norm(self._run_22l_chunk(h, s, e, k_buf, v_buf, self.n_layers, mask), (self.d,), self.norm_w, self.eps)
                last_h = h[:, -1:, :]
            else:
                xf = x_c.float()
                ux = self.u_proj(xf).to(torch.bfloat16)
                z = x_c + self.init_proj(xf).to(torch.bfloat16) if self.init_proj is not None else x_c
                # Loop 0 writes temp KV(z_0) into [s:e], Loop 1 overwrites [s:e] with committed KV(z_1)
                for _ in range(min(2, K_max)):
                    f_out = self._run_22l_chunk(z, s, e, k_buf, v_buf, 0, mask)
                    cand = F.rms_norm(f_out + ux, (self.d,), self.norm_w, self.eps)
                    z = self.one_minus_beta_bf16 * z + self.beta_bf16 * cand
                last_h = z[:, -1:, :]
            del mask

        logits = F.linear(last_h, self.lm_head_w)
        eos = self.tok.eos_token_id
        gen: List[int] = []
        gen_ks: List[int] = []

        for step in range(max_new):
            nxt = _sample_next(logits[:, -1, :], temperature, top_p)
            tid = int(nxt.item())
            gen.append(tid)
            if tid == eos:
                break

            pos = T + step
            x_tok = F.embedding(nxt, self.embed_w)
            if not self.is_deq:
                h = F.rms_norm(self._run_22l_chunk(x_tok, pos, pos + 1, k_buf, v_buf, 0, None), (self.d,), self.norm_w, self.eps)
                h = F.rms_norm(self._run_22l_chunk(h, pos, pos + 1, k_buf, v_buf, self.n_layers, None), (self.d,), self.norm_w, self.eps)
                logits = F.linear(h, self.lm_head_w)
                gen_ks.append(2)
            else:
                xf = x_tok.float()
                ux = self.u_proj(xf).to(torch.bfloat16)
                z = x_tok + self.init_proj(xf).to(torch.bfloat16) if self.init_proj is not None else x_tok

                # Loop 0 -> commits KV(z_0) at slot pos
                f0 = self._run_22l_chunk(z, pos, pos + 1, k_buf, v_buf, 0, None)
                z = self.one_minus_beta_bf16 * z + self.beta_bf16 * F.rms_norm(f0 + ux, (self.d,), self.norm_w, self.eps)

                if K_max > 1 and exit_conf > 0.0:
                    lg1 = F.linear(z, self.lm_head_w)
                    lg1_f = lg1[:, -1, :].float()
                    conf = float(torch.exp(lg1_f.max(dim=-1).values - torch.logsumexp(lg1_f, dim=-1)).item())
                    if conf >= exit_conf:
                        logits = lg1
                        gen_ks.append(1)
                        continue

                if K_max >= 2:
                    # Loop 1 -> overwrites slot pos with committed KV(z_1)
                    f1 = self._run_22l_chunk(z, pos, pos + 1, k_buf, v_buf, 0, None)
                    z = self.one_minus_beta_bf16 * z + self.beta_bf16 * F.rms_norm(f1 + ux, (self.d,), self.norm_w, self.eps)

                if K_max >= 3:
                    # Save committed KV(z_1) at slot pos, run read-only refinement loops, then restore
                    saved_k = k_buf[:, :, :, pos : pos + 1, :].clone()
                    saved_v = v_buf[:, :, :, pos : pos + 1, :].clone()
                    for _ in range(2, K_max):
                        fk = self._run_22l_chunk(z, pos, pos + 1, k_buf, v_buf, 0, None)
                        z = self.one_minus_beta_bf16 * z + self.beta_bf16 * F.rms_norm(fk + ux, (self.d,), self.norm_w, self.eps)
                    k_buf[:, :, :, pos : pos + 1, :].copy_(saved_k)
                    v_buf[:, :, :, pos : pos + 1, :].copy_(saved_v)

                logits = F.linear(z, self.lm_head_w)
                gen_ks.append(K_max)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        del k_buf, v_buf
        meta = {
            "prompt_tokens": T,
            "exit_rate": round(sum(1 for k in gen_ks if k == 1) / max(1, len(gen_ks)), 4),
            "avg_k": round(sum(gen_ks) / max(1, len(gen_ks)), 3),
        }
        return self.tok.decode(gen, skip_special_tokens=True), len(gen), dt, meta

    def _run_22l_decode_batch(
        self,
        h: torch.Tensor,
        slot_idx: torch.Tensor,
        pos_b: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        kv_offset: int,
        attn_mask: torch.Tensor,
        is_full_batch: bool,
    ) -> torch.Tensor:
        b_sub = h.shape[0]
        cos = self.cos_tab.index_select(0, pos_b).view(b_sub, 1, 1, self.head_dim)
        sin = self.sin_tab.index_select(0, pos_b).view(b_sub, 1, 1, self.head_dim)
        max_e = int(pos_b.max().item()) + 1
        # Zero-copy slice whenever slot_idx is contiguous (covers full batch, b_sub=1, and contiguous subsets!)
        s_list = slot_idx.tolist()
        is_contig = is_full_batch or (len(s_list) > 0 and s_list == list(range(s_list[0], s_list[0] + len(s_list))))
        s0, s1 = (0, k_buf.shape[1]) if is_full_batch else (s_list[0], s_list[-1] + 1)
        mask_sub = attn_mask[s0:s1, :, :, :max_e] if is_contig else attn_mask.index_select(0, slot_idx)[:, :, :, :max_e]
        for i, layer in enumerate(self.layers):
            residual = h
            hn = F.rms_norm(h, (self.d,), layer.ln1_w, self.eps)
            qkv = F.linear(hn, layer.qkv_w)
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q.view(b_sub, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(b_sub, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(b_sub, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = _apply_rope(q, k, cos, sin)
            slot = kv_offset + i
            k_buf[slot][slot_idx, :, pos_b, :] = k.squeeze(2)
            v_buf[slot][slot_idx, :, pos_b, :] = v.squeeze(2)
            if is_contig:
                k_all = k_buf[slot, s0:s1, :, :max_e, :]
                v_all = v_buf[slot, s0:s1, :, :max_e, :]
            else:
                # Slice :max_e BEFORE index_select so we never copy unallocated tail past max_e!
                k_all = k_buf[slot, :, :, :max_e, :].index_select(0, slot_idx)
                v_all = v_buf[slot, :, :, :max_e, :].index_select(0, slot_idx)
            # Reshape GQA [B, H_q, 1, D] -> [B, H_kv, G, D] so cuDNN/Efficient SDPA runs WITHOUT 6x repeat_kv (6.6x faster!)
            q_g = q.view(b_sub, self.n_kv_heads, self.n_kv_groups, self.head_dim)
            out = F.scaled_dot_product_attention(q_g, k_all, v_all, attn_mask=mask_sub, is_causal=False, enable_gqa=False)
            out = out.reshape(b_sub, 1, self.q_dim)
            h = residual + F.linear(out, layer.o_w)
            hn2 = F.rms_norm(h, (self.d,), layer.ln2_w, self.eps)
            gu = F.linear(hn2, layer.gu_w)
            g, u = gu.chunk(2, dim=-1)
            h = h + F.linear(F.silu(g) * u, layer.down_w)
        return h

    def _run_22l_chunk_fa(
        self,
        h: torch.Tensor,
        s: int,
        e: int,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        kv_offset: int,
        slot_b: int,
    ) -> torch.Tensor:
        c_len = e - s
        cos = self.cos_tab[s:e].view(1, c_len, 1, self.head_dim)
        sin = self.sin_tab[s:e].view(1, c_len, 1, self.head_dim)
        seqlens = torch.tensor([s], dtype=torch.int32, device=self.device)
        bidx = torch.tensor([slot_b], dtype=torch.int32, device=self.device)
        for i, layer in enumerate(self.layers):
            residual = h
            hn = F.rms_norm(h, (self.d,), layer.ln1_w, self.eps)
            qkv = F.linear(hn, layer.qkv_w)
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q.view(1, c_len, self.n_heads, self.head_dim)
            k = k.view(1, c_len, self.n_kv_heads, self.head_dim)
            v = v.view(1, c_len, self.n_kv_heads, self.head_dim)
            q, k = _apply_rope(q, k, cos, sin)
            slot = kv_offset + i
            out = _flash_attn_kv(
                q,
                k_buf[slot],
                v_buf[slot],
                k=k,
                v=v,
                cache_seqlens=seqlens,
                cache_batch_idx=bidx,
                causal=True,
            )
            out = out.reshape(1, c_len, self.q_dim)
            h = residual + F.linear(out, layer.o_w)
            hn2 = F.rms_norm(h, (self.d,), layer.ln2_w, self.eps)
            gu = F.linear(hn2, layer.gu_w)
            g, u = gu.chunk(2, dim=-1)
            h = h + F.linear(F.silu(g) * u, layer.down_w)
        return h

    def _run_22l_decode_batch_fa(
        self,
        h: torch.Tensor,
        slot_idx: torch.Tensor,
        pos_b: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        kv_offset: int,
    ) -> torch.Tensor:
        b_sub = h.shape[0]
        cos = self.cos_tab.index_select(0, pos_b).view(b_sub, 1, 1, self.head_dim)
        sin = self.sin_tab.index_select(0, pos_b).view(b_sub, 1, 1, self.head_dim)
        seqlens_i32 = pos_b.to(torch.int32)
        bidx_i32 = slot_idx.to(torch.int32)
        for i, layer in enumerate(self.layers):
            residual = h
            hn = F.rms_norm(h, (self.d,), layer.ln1_w, self.eps)
            qkv = F.linear(hn, layer.qkv_w)
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q.view(b_sub, 1, self.n_heads, self.head_dim)
            k = k.view(b_sub, 1, self.n_kv_heads, self.head_dim)
            v = v.view(b_sub, 1, self.n_kv_heads, self.head_dim)
            q, k = _apply_rope(q, k, cos, sin)
            slot = kv_offset + i
            out = _flash_attn_kv(
                q,
                k_buf[slot],
                v_buf[slot],
                k=k,
                v=v,
                cache_seqlens=seqlens_i32,
                cache_batch_idx=bidx_i32,
                causal=True,
            )
            out = out.reshape(b_sub, 1, self.q_dim)
            h = residual + F.linear(out, layer.o_w)
            hn2 = F.rms_norm(h, (self.d,), layer.ln2_w, self.eps)
            gu = F.linear(hn2, layer.gu_w)
            g, u = gu.chunk(2, dim=-1)
            h = h + F.linear(F.silu(g) * u, layer.down_w)
        return h

    @torch.inference_mode()
    def generate_chat_continuous_batch(
        self,
        jobs: List[Tuple[int, str, int]],
        enable_thinking: bool,
        max_new: int,
        temperature: float,
        top_p: float,
        K_max: int,
        exit_conf: float,
        batch_size: int = 5,
        prefill_chunk: int = 1024,
        on_complete=None,
    ) -> List[Tuple[int, str, int, float, dict]]:
        """Continuous-batching pool of `batch_size` slots (OOM-proof on 22 GiB L4 up to 24K+ tokens)."""
        if not jobs:
            return []
        b_pool = min(batch_size, len(jobs))
        # Tokenize all prompts up front to size KV buffer safely
        tok_jobs = []
        max_plen = 0
        for job_id, prompt, seed in jobs:
            pids = self.tok.format_chat_ids(prompt, enable_thinking=enable_thinking)
            max_plen = max(max_plen, len(pids))
            tok_jobs.append((job_id, pids, seed))

        cap = max_plen + max_new + 8
        self._ensure_rope(cap)
        n_kv_slots = self.n_layers if self.is_deq else (self.n_layers * self.num_loops)
        use_fa = self.use_flash_attn
        if use_fa:
            # FlashAttention KV layout: [n_kv_slots, b_pool, cap, n_kv_heads, head_dim] — zero transpose, zero attn_mask!
            k_buf = torch.empty((n_kv_slots, b_pool, cap, self.n_kv_heads, self.head_dim), dtype=torch.bfloat16, device=self.device)
            v_buf = torch.empty((n_kv_slots, b_pool, cap, self.n_kv_heads, self.head_dim), dtype=torch.bfloat16, device=self.device)
            attn_mask = None
        else:
            k_buf = torch.zeros((n_kv_slots, b_pool, self.n_kv_heads, cap, self.head_dim), dtype=torch.bfloat16, device=self.device)
            v_buf = torch.zeros((n_kv_slots, b_pool, self.n_kv_heads, cap, self.head_dim), dtype=torch.bfloat16, device=self.device)
            attn_mask = torch.zeros((b_pool, 1, 1, cap), dtype=torch.bool, device=self.device)
        eos = self.tok.eos_token_id

        queue = list(tok_jobs)
        slots: List[Optional[dict]] = [None] * b_pool
        finished: List[Tuple[int, str, int, float, dict]] = []

        # Lazy CUDA-Graph cache for full-batch (b_pool) 22-layer decode (eliminates ~40 ms/step eager Python overhead on H100!)
        use_graph = self.device.type == "cuda" and cap >= 16
        g_h_in = torch.zeros((b_pool, 1, self.d), dtype=torch.bfloat16, device=self.device) if use_graph else None
        g_h_out = torch.zeros((b_pool, 1, self.d), dtype=torch.bfloat16, device=self.device) if use_graph else None
        g_pos = torch.zeros((b_pool,), dtype=torch.long, device=self.device) if use_graph else None
        g_pos_i32 = torch.zeros((b_pool,), dtype=torch.int32, device=self.device) if use_graph else None
        g_slots = torch.arange(b_pool, dtype=torch.long, device=self.device) if use_graph else None
        g_slots_i32 = torch.arange(b_pool, dtype=torch.int32, device=self.device) if use_graph else None
        sdpa_buckets = sorted({min(cap, b_len) for b_len in (1024, 2048, 4096, 8192, 12288, 16384, 20480, cap)})
        captured_graphs: Dict[Tuple[int, int], torch.cuda.CUDAGraph] = {}

        def _body_static_sdpa(kv_off: int, l_buck: int) -> None:
            h = g_h_in
            cos = self.cos_tab.index_select(0, g_pos).view(b_pool, 1, 1, self.head_dim)
            sin = self.sin_tab.index_select(0, g_pos).view(b_pool, 1, 1, self.head_dim)
            mask_sub = attn_mask[:, :, :, :l_buck]
            for i, layer in enumerate(self.layers):
                residual = h
                hn = F.rms_norm(h, (self.d,), layer.ln1_w, self.eps)
                qkv = F.linear(hn, layer.qkv_w)
                q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
                q = q.view(b_pool, 1, self.n_heads, self.head_dim).transpose(1, 2)
                k = k.view(b_pool, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
                v = v.view(b_pool, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
                q, k = _apply_rope(q, k, cos, sin)
                slot = kv_off + i
                k_buf[slot][g_slots, :, g_pos, :] = k.squeeze(2)
                v_buf[slot][g_slots, :, g_pos, :] = v.squeeze(2)
                q_g = q.view(b_pool, self.n_kv_heads, self.n_kv_groups, self.head_dim)
                out = F.scaled_dot_product_attention(
                    q_g, k_buf[slot, :, :, :l_buck, :], v_buf[slot, :, :, :l_buck, :], attn_mask=mask_sub, is_causal=False, enable_gqa=False
                )
                out = out.reshape(b_pool, 1, self.q_dim)
                h = residual + F.linear(out, layer.o_w)
                hn2 = F.rms_norm(h, (self.d,), layer.ln2_w, self.eps)
                gu = F.linear(hn2, layer.gu_w)
                g, u = gu.chunk(2, dim=-1)
                h = h + F.linear(F.silu(g) * u, layer.down_w)
            g_h_out.copy_(h)

        def _body_static_fa(kv_off: int) -> None:
            h = g_h_in
            cos = self.cos_tab.index_select(0, g_pos).view(b_pool, 1, 1, self.head_dim)
            sin = self.sin_tab.index_select(0, g_pos).view(b_pool, 1, 1, self.head_dim)
            for i, layer in enumerate(self.layers):
                residual = h
                hn = F.rms_norm(h, (self.d,), layer.ln1_w, self.eps)
                qkv = F.linear(hn, layer.qkv_w)
                q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
                q = q.view(b_pool, 1, self.n_heads, self.head_dim)
                k = k.view(b_pool, 1, self.n_kv_heads, self.head_dim)
                v = v.view(b_pool, 1, self.n_kv_heads, self.head_dim)
                q, k = _apply_rope(q, k, cos, sin)
                slot = kv_off + i
                out = _flash_attn_kv(
                    q, k_buf[slot], v_buf[slot], k=k, v=v, cache_seqlens=g_pos_i32, cache_batch_idx=g_slots_i32, causal=True
                )
                out = out.reshape(b_pool, 1, self.q_dim)
                h = residual + F.linear(out, layer.o_w)
                hn2 = F.rms_norm(h, (self.d,), layer.ln2_w, self.eps)
                gu = F.linear(hn2, layer.gu_w)
                g, u = gu.chunk(2, dim=-1)
                h = h + F.linear(F.silu(g) * u, layer.down_w)
            g_h_out.copy_(h)

        def _get_graph(kv_off: int, l_buck: int) -> torch.cuda.CUDAGraph:
            gkey = (kv_off, l_buck)
            g = captured_graphs.get(gkey)
            if g is not None:
                return g
            # Capture into scratch index cap-1 (always unmasked/unused) so live KV entries are untouched!
            g_pos.fill_(cap - 1)
            g_pos_i32.fill_(cap - 1)
            s_cap = torch.cuda.Stream()
            s_cap.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_cap):
                for _ in range(2):
                    if use_fa:
                        _body_static_fa(kv_off)
                    else:
                        _body_static_sdpa(kv_off, l_buck)
            torch.cuda.current_stream().wait_stream(s_cap)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                if use_fa:
                    _body_static_fa(kv_off)
                else:
                    _body_static_sdpa(kv_off, l_buck)
            torch.cuda.synchronize()
            captured_graphs[gkey] = g
            return g

        def _decode_22l(h_in: torch.Tensor, s_idx: torch.Tensor, p_b: torch.Tensor, kv_off: int, is_f: bool, max_pos: int) -> torch.Tensor:
            if use_graph and is_f:
                if use_fa:
                    g = _get_graph(kv_off, 0)
                    g_h_in.copy_(h_in)
                    g_pos.copy_(p_b)
                    g_pos_i32.copy_(p_b)
                    g.replay()
                    return g_h_out.clone()
                else:
                    need = max_pos + 1
                    l_buck = cap
                    for bl in sdpa_buckets:
                        if bl >= need:
                            l_buck = bl
                            break
                    g = _get_graph(kv_off, l_buck)
                    g_h_in.copy_(h_in)
                    g_pos.copy_(p_b)
                    g.replay()
                    return g_h_out.clone()
            if use_fa:
                return self._run_22l_decode_batch_fa(h_in, s_idx, p_b, k_buf, v_buf, kv_off)
            return self._run_22l_decode_batch(h_in, s_idx, p_b, k_buf, v_buf, kv_off, attn_mask, is_f)

        def _fill_slot(b: int) -> None:
            if not queue:
                slots[b] = None
                if attn_mask is not None:
                    attn_mask[b].zero_()
                    # Keep index 0 unmasked for dummy CUDA-Graph rows so softmax never sees all -inf -> NaN
                    attn_mask[b, 0, 0, 0] = True
                return
            job_id, pids, seed = queue.pop(0)
            plen = len(pids)
            t0 = time.perf_counter()
            ids_t = torch.tensor([pids], dtype=torch.long, device=self.device)
            k_view = None if use_fa else k_buf[:, b : b + 1, :, :, :]
            v_view = None if use_fa else v_buf[:, b : b + 1, :, :, :]
            last_h = None
            for s in range(0, plen, prefill_chunk):
                e = min(plen, s + prefill_chunk)
                c_len = e - s
                mask = None
                if not use_fa and s > 0 and c_len > 1:
                    mask = torch.ones((1, 1, c_len, e), dtype=torch.bool, device=self.device)
                    mask[..., s:] = torch.tril(torch.ones((c_len, c_len), dtype=torch.bool, device=self.device))
                x_c = F.embedding(ids_t[:, s:e], self.embed_w)
                if not self.is_deq:
                    if use_fa:
                        h = F.rms_norm(self._run_22l_chunk_fa(x_c, s, e, k_buf, v_buf, 0, b), (self.d,), self.norm_w, self.eps)
                        h = F.rms_norm(self._run_22l_chunk_fa(h, s, e, k_buf, v_buf, self.n_layers, b), (self.d,), self.norm_w, self.eps)
                    else:
                        h = F.rms_norm(self._run_22l_chunk(x_c, s, e, k_view, v_view, 0, mask), (self.d,), self.norm_w, self.eps)
                        h = F.rms_norm(self._run_22l_chunk(h, s, e, k_view, v_view, self.n_layers, mask), (self.d,), self.norm_w, self.eps)
                    last_h = h[:, -1:, :]
                else:
                    xf = x_c.float()
                    ux = self.u_proj(xf).to(torch.bfloat16)
                    z = x_c + self.init_proj(xf).to(torch.bfloat16) if self.init_proj is not None else x_c
                    for _ in range(min(2, K_max)):
                        if use_fa:
                            f_out = self._run_22l_chunk_fa(z, s, e, k_buf, v_buf, 0, b)
                        else:
                            f_out = self._run_22l_chunk(z, s, e, k_view, v_view, 0, mask)
                        cand = F.rms_norm(f_out + ux, (self.d,), self.norm_w, self.eps)
                        z = self.one_minus_beta_bf16 * z + self.beta_bf16 * cand
                    last_h = z[:, -1:, :]
                del mask
            if attn_mask is not None:
                attn_mask[b].zero_()
                attn_mask[b, 0, 0, :plen] = True
            gen_rng = torch.Generator(device=self.device).manual_seed(seed)
            lg0 = F.linear(last_h, self.lm_head_w)
            nxt0 = _sample_next(lg0[:, -1, :], temperature, top_p, [gen_rng])
            tid0 = int(nxt0.item())
            st = {
                "job_id": job_id,
                "plen": plen,
                "pos": plen,
                "gen": [tid0],
                "ks": [],
                "t0": t0,
                "rng": gen_rng,
                "nxt": tid0,
            }
            if tid0 == eos or max_new <= 1:
                dt = time.perf_counter() - t0
                meta = {"prompt_tokens": plen, "exit_rate": 0.0, "avg_k": float(K_max)}
                res = (job_id, self.tok.decode(st["gen"], skip_special_tokens=True), len(st["gen"]), dt, meta)
                finished.append(res)
                if on_complete is not None:
                    on_complete(res)
                _fill_slot(b)
            else:
                slots[b] = st

        for b in range(b_pool):
            _fill_slot(b)

        while any(s is not None for s in slots):
            act_b = [b for b, s in enumerate(slots) if s is not None]
            b_sub = len(act_b)
            # When CUDA Graphs are enabled, ALWAYS run the full b_pool graph (empty tail slots write to scratch cap-1)!
            # Eliminates the 8x slowdown when b_sub drops below b_pool at the tail of a 30-problem AIME suite!
            if use_graph and not use_fa:
                is_full = True
                slot_idx = g_slots
                pos_list = [slots[b]["pos"] if slots[b] is not None else (cap - 1) for b in range(b_pool)]
                max_pos = max(slots[b]["pos"] for b in act_b)
                pos_b = torch.tensor(pos_list, dtype=torch.long, device=self.device)
                tok_b = torch.tensor([[slots[b]["nxt"] if slots[b] is not None else 0] for b in range(b_pool)], dtype=torch.long, device=self.device)
                act_idx_t = torch.tensor(act_b, dtype=torch.long, device=self.device)
                act_pos_t = torch.tensor([slots[b]["pos"] for b in act_b], dtype=torch.long, device=self.device)
                attn_mask[act_idx_t, 0, 0, act_pos_t] = True
                run_n = b_pool
            else:
                is_full = b_sub == b_pool and act_b == list(range(b_pool))
                slot_idx = torch.tensor(act_b, dtype=torch.long, device=self.device)
                pos_list = [slots[b]["pos"] for b in act_b]
                max_pos = max(pos_list)
                pos_b = torch.tensor(pos_list, dtype=torch.long, device=self.device)
                tok_b = torch.tensor([[slots[b]["nxt"]] for b in act_b], dtype=torch.long, device=self.device)
                if attn_mask is not None:
                    attn_mask[slot_idx, 0, 0, pos_b] = True
                run_n = b_sub

            x_tok = F.embedding(tok_b, self.embed_w)  # [run_n, 1, d]
            if not self.is_deq:
                h = F.rms_norm(_decode_22l(x_tok, slot_idx, pos_b, 0, is_full, max_pos), (self.d,), self.norm_w, self.eps)
                h = F.rms_norm(_decode_22l(h, slot_idx, pos_b, self.n_layers, is_full, max_pos), (self.d,), self.norm_w, self.eps)
                logits_b = F.linear(h, self.lm_head_w)
                step_ks = [2] * run_n
            else:
                xf = x_tok.float()
                ux = self.u_proj(xf).to(torch.bfloat16)
                z = x_tok + self.init_proj(xf).to(torch.bfloat16) if self.init_proj is not None else x_tok

                # Loop 0 -> writes KV(z_0) into each slot's pos
                f0 = _decode_22l(z, slot_idx, pos_b, 0, is_full, max_pos)
                z = self.one_minus_beta_bf16 * z + self.beta_bf16 * F.rms_norm(f0 + ux, (self.d,), self.norm_w, self.eps)

                if K_max > 1 and exit_conf > 0.0:
                    lg1 = F.linear(z, self.lm_head_w)  # [run_n, 1, V]
                    lg1_f = lg1[:, -1, :].float()
                    confs = torch.exp(lg1_f.max(dim=-1).values - torch.logsumexp(lg1_f, dim=-1))
                    stay_mask = confs < exit_conf
                    if use_graph and not use_fa:
                        # Inactive dummy slots never trigger Loop 1 on their own
                        act_bool = torch.tensor([slots[b] is not None for b in range(b_pool)], dtype=torch.bool, device=self.device)
                        stay_mask = stay_mask & act_bool
                    stay_local = stay_mask.nonzero(as_tuple=False).squeeze(-1)
                    step_ks = [1] * run_n
                    logits_b = lg1
                    if stay_local.numel() > 0:
                        if use_graph and is_full and not use_fa:
                            # Fast CUDA-Graph path for adaptive early exit: replay full-batch Loop 1 graph (6ms vs 65ms eager!),
                            # then restore the 1-token KV(z_0) slice (~2 MB) on exited slots so KV state is 100% bit-exact!
                            ex_mask = ~stay_mask
                            has_ex = bool(ex_mask.any().item())
                            if has_ex:
                                # PyTorch moves non-adjacent tensor indices (dims 1 & 3) to dim 0 -> [b_pool, n_layers, H_kv, D]
                                saved_k0 = k_buf[:, g_slots, :, pos_b, :].clone()
                                saved_v0 = v_buf[:, g_slots, :, pos_b, :].clone()
                            f1 = _decode_22l(z, slot_idx, pos_b, 0, True, max_pos)
                            z2 = self.one_minus_beta_bf16 * z + self.beta_bf16 * F.rms_norm(f1 + ux, (self.d,), self.norm_w, self.eps)
                            if has_ex:
                                ex_slots = g_slots[ex_mask]
                                ex_pos = pos_b[ex_mask]
                                k_buf[:, ex_slots, :, ex_pos, :] = saved_k0[ex_mask]
                                v_buf[:, ex_slots, :, ex_pos, :] = saved_v0[ex_mask]
                            logits_b[stay_local] = F.linear(z2.index_select(0, stay_local), self.lm_head_w)
                        else:
                            s_slots = slot_idx.index_select(0, stay_local)
                            s_pos = pos_b.index_select(0, stay_local)
                            s_z = z.index_select(0, stay_local)
                            s_ux = ux.index_select(0, stay_local)
                            s_full = is_full and (stay_local.numel() == b_pool)
                            f1 = _decode_22l(s_z, s_slots, s_pos, 0, s_full, max_pos)
                            s_z = self.one_minus_beta_bf16 * s_z + self.beta_bf16 * F.rms_norm(f1 + s_ux, (self.d,), self.norm_w, self.eps)
                            logits_b[stay_local] = F.linear(s_z, self.lm_head_w)
                        for loc in stay_local.tolist():
                            step_ks[loc] = 2
                else:
                    if K_max >= 2:
                        f1 = _decode_22l(z, slot_idx, pos_b, 0, is_full, max_pos)
                        z = self.one_minus_beta_bf16 * z + self.beta_bf16 * F.rms_norm(f1 + ux, (self.d,), self.norm_w, self.eps)
                    logits_b = F.linear(z, self.lm_head_w)
                    step_ks = [min(2, K_max)] * run_n

            gens = [slots[b]["rng"] for b in act_b]
            if use_graph and not use_fa:
                act_logits = logits_b[act_idx_t, -1, :]
                act_ks = [step_ks[b] for b in act_b]
            else:
                act_logits = logits_b[:, -1, :]
                act_ks = step_ks
            nxts = _sample_next(act_logits, temperature, top_p, gens).squeeze(-1).tolist()

            for loc, b in enumerate(act_b):
                st = slots[b]
                st["pos"] += 1
                st["ks"].append(act_ks[loc])
                tid = int(nxts[loc])
                st["gen"].append(tid)
                st["nxt"] = tid
                # Ultra-conservative dead-loop breaker: only stops if last 512 tokens have <=32 unique 16-grams (>93% pure repetition)
                dead_loop = False
                g_len = len(st["gen"])
                if g_len >= 512 and (g_len % 64 == 0):
                    tail = st["gen"][-512:]
                    u16 = len({tuple(tail[j : j + 16]) for j in range(0, 512 - 15)})
                    if u16 <= 32:
                        dead_loop = True
                if tid == eos or g_len >= max_new or dead_loop:
                    dt = time.perf_counter() - st["t0"]
                    ks = st["ks"]
                    meta = {
                        "prompt_tokens": st["plen"],
                        "exit_rate": round(sum(1 for k in ks if k == 1) / max(1, len(ks)), 4),
                        "avg_k": round(sum(ks) / max(1, len(ks)), 3),
                    }
                    res = (st["job_id"], self.tok.decode(st["gen"], skip_special_tokens=True), len(st["gen"]), dt, meta)
                    finished.append(res)
                    if on_complete is not None:
                        on_complete(res)
                    _fill_slot(b)

        captured_graphs.clear()
        del k_buf, v_buf, attn_mask
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return finished


# ---------------------------------------------------------------------------
# Benchmarks (100% IDENTICAL prompts, seeds, and scoring to alfi's bench_patched.py)
# ---------------------------------------------------------------------------

def run_schema(eng: DEQBenchEngine, cache: dict, out_path: Path, K_max: int, exit_conf: float, max_tokens: int = 96) -> None:
    if "schema_validity" in cache:
        print(f"=== schema: cached {cache['schema_validity']}, skipping ===", flush=True)
        return
    print("\n=== Structured JSON (50) + XML tool-call (50) schema validity ===", flush=True)
    rng = random.Random(2026)
    cities = ["Seattle", "Tokyo", "Berlin", "Toronto", "Austin", "Singapore", "Dublin", "Osaka"]
    names = ["Maya Lin", "Alex Rivera", "Kenji Sato", "Nadia Patel", "Sam Chen", "Elena Novak"]

    json_jobs = []
    for _ in range(50):
        nm, age, city = rng.choice(names), rng.randint(21, 68), rng.choice(cities)
        prompt = f'Extract name, age (integer), and city from "{nm} is {age} years old and lives in {city}." Reply with ONLY a valid JSON object containing exactly those three keys.'
        json_jobs.append((prompt, (nm, age, city)))
    xml_jobs = []
    for _ in range(50):
        city = rng.choice(cities)
        unit = rng.choice(["celsius", "fahrenheit"])
        prompt = (
            f'Emit a single XML tool call to `get_weather` with parameters city="{city}" and unit="{unit}". '
            "Format strictly as <tool_call><name>get_weather</name><arguments><city>...</city><unit>...</unit></arguments></tool_call>. Reply with ONLY that XML."
        )
        xml_jobs.append((prompt, (city, unit)))

    t0 = time.perf_counter()
    j_ok = 0
    ex_rates: List[float] = []
    for idx, (prompt, (nm, age, city)) in enumerate(json_jobs):
        txt, _, _, meta = eng.generate_chat(prompt, False, max_tokens, 0.0, 1.0, K_max=K_max, exit_conf=exit_conf)
        ex_rates.append(meta["exit_rate"])
        clean = re.sub(r"^```json\s*|\s*```$", "", txt.strip()).strip()
        try:
            obj = json.loads(clean)
            if isinstance(obj, dict) and set(obj.keys()) == {"name", "age", "city"} and obj["name"] == nm and obj["age"] == age and obj["city"] == city:
                j_ok += 1
        except Exception:
            pass
        if (idx + 1) % 10 == 0:
            print(f"  JSON {idx+1}/50 ok={j_ok} ({time.perf_counter()-t0:.0f}s)", flush=True)

    x_ok = 0
    for idx, (prompt, (city, unit)) in enumerate(xml_jobs):
        txt, _, _, meta = eng.generate_chat(prompt, False, max_tokens, 0.0, 1.0, K_max=K_max, exit_conf=exit_conf)
        ex_rates.append(meta["exit_rate"])
        clean = re.sub(r"^```xml\s*|\s*```$", "", txt.strip()).strip()
        try:
            root = ET.fromstring(clean)
            n = root.findtext("name")
            c = root.findtext("arguments/city")
            u = root.findtext("arguments/unit")
            if n == "get_weather" and c == city and u == unit:
                x_ok += 1
        except Exception:
            pass
        if (idx + 1) % 10 == 0:
            print(f"  XML {idx+1}/50 ok={x_ok} ({time.perf_counter()-t0:.0f}s)", flush=True)

    avg_ex = round(sum(ex_rates) / max(1, len(ex_rates)), 4)
    print(f"  JSON exact-3-key valid: {j_ok}/50 | XML tool_call valid: {x_ok}/50 | avg_exit={avg_ex*100:.1f}% ({time.perf_counter()-t0:.0f}s)", flush=True)
    cache["schema_validity"] = {"json_exact": j_ok, "json_total": 50, "xml_exact": x_ok, "xml_total": 50, "avg_exit_rate": avg_ex}
    out_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _make_filler_sents() -> List[str]:
    return [
        "Quarterly regional logistics reviews indicate steady warehouse throughput across northern distribution hubs during mild weather periods.",
        "Software teams maintaining distributed services benefit from structured telemetry logs, deterministic retries, and clear circuit-breaker thresholds.",
        "Botanical surveys conducted along coastal limestone cliffs documented several drought-tolerant shrub species recovering after seasonal rainfall.",
        "Archive librarians cataloged nineteenth-century shipping manifests, noting freight insurance practices and harbor turnaround durations.",
        "Materials scientists evaluated ceramic thermal barriers under cyclic heating to quantify microcrack propagation across sintered grain boundaries.",
        "Municipal transit planners compared off-peak headway schedules on light rail corridors serving university campuses and hospital districts.",
    ]


def _make_ruler_prompt(task: str, ctx_chars_target: int, seed: int) -> Tuple[str, List[str]]:
    rng = random.Random(seed)
    sents = _make_filler_sents()

    def fill(chars: int) -> str:
        out = []
        n = 0
        while n < chars:
            s = rng.choice(sents) + " "
            out.append(s)
            n += len(s)
        return "".join(out)

    if task == "multi_needle":
        names = ["Orion", "Vesper", "Tundra", "Cobalt"]
        pairs = [(nm, f"{rng.randint(100000, 999999)}") for nm in names]
        parts = []
        seg = ctx_chars_target // (len(pairs) + 1)
        for nm, code in pairs:
            parts.append(fill(seg))
            parts.append(f"\n[LOG] Secret passkey for vault {nm} is {code}.\n")
        parts.append(fill(seg))
        q = "List the exact six-digit passkeys for vaults Orion, Vesper, Tundra, and Cobalt."
        return "Read carefully:\n\n" + "".join(parts) + "\n\n" + q, [c for _, c in pairs]

    if task == "var_tracking":
        vnames = [f"var_{k}" for k in range(6)]
        val = f"{rng.randint(10000, 99999)}"
        seg = ctx_chars_target // (len(vnames) + 1)
        parts = [fill(seg // 2), f"\n{vnames[0]} = {val}\n"]
        for i in range(1, len(vnames)):
            parts.append(fill(seg))
            parts.append(f"\n{vnames[i]} = {vnames[i-1]}\n")
        parts.append(fill(seg // 2))
        q = f"What is the final numeric value of {vnames[-1]}? Reply with ONLY the digits."
        return "Trace the variable assignments in this log:\n\n" + "".join(parts) + "\n\n" + q, [val]

    seg = ctx_chars_target // 16
    target = f"TAG_{rng.randint(100,999)}"
    parts = []
    pos_set = set(rng.sample(range(15), 5))
    for i in range(15):
        parts.append(fill(seg))
        if i in pos_set:
            parts.append(f"\nALERT_CODE={target}\n")
        else:
            parts.append(f"\nALERT_CODE=TAG_{rng.randint(1000,9999)}\n")
    parts.append(fill(seg))
    q = "Which ALERT_CODE appears the most times (5 times)? Reply with ONLY the code."
    return "Inspect the alert stream:\n\n" + "".join(parts) + "\n\n" + q, [target]


def run_ruler(
    eng: DEQBenchEngine,
    lengths: List[int],
    trials: int,
    cache: dict,
    out_path: Path,
    K_max: int,
    exit_conf: float,
    prefill_chunk: int = 1024,
) -> None:
    ruler_out = cache.get("ruler", {})
    for ctx_k in lengths:
        key = f"{ctx_k}k"
        if key in ruler_out:
            print(f"=== RULER {key}: cached {ruler_out[key]}, skipping ===", flush=True)
            continue
        print(f"\n=== RULER {ctx_k}K (trials={trials}) ===", flush=True)
        char_target = int(ctx_k * 1024 * 4.2) - 500
        by_task: Dict[str, List[float]] = {}
        actual_toks: List[int] = []
        t0 = time.perf_counter()
        for task in ("multi_needle", "var_tracking", "frequent_key"):
            for t in range(trials):
                prompt, golds = _make_ruler_prompt(task, char_target, seed=1000 * ctx_k + t * 31 + len(task))
                txt, ntok, dt, meta = eng.generate_chat(
                    prompt, False, 96, 0.0, 1.0, K_max=K_max, exit_conf=exit_conf, prefill_chunk=prefill_chunk
                )
                actual_toks.append(meta["prompt_tokens"])
                score = sum(1 for g in golds if g in txt) / len(golds)
                by_task.setdefault(task, []).append(score)
                print(
                    f"  RULER {ctx_k}K {task:12s} #{t+1}: score={score:.2f} (ctx={meta['prompt_tokens']} tok, "
                    f"{dt:.1f}s, {ntok} gen, ex={meta['exit_rate']*100:.0f}%) -> {txt[:80]!r}",
                    flush=True,
                )
                torch.cuda.empty_cache()
        summary = {k: round(sum(v) / len(v), 4) for k, v in by_task.items()}
        overall = sum(summary.values()) / len(summary)
        elapsed = time.perf_counter() - t0
        avg_ctx = round(sum(actual_toks) / max(1, len(actual_toks)))
        print(f"  RULER {ctx_k:3d}K (~{avg_ctx} tok): overall={overall*100:5.1f}% | {summary} ({elapsed:.1f}s)", flush=True)
        ruler_out[key] = {
            "overall": round(overall, 4),
            "by_task": summary,
            "avg_actual_tokens": avg_ctx,
            "elapsed_s": round(elapsed, 1),
        }
        cache["ruler"] = ruler_out
        out_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _extract_boxed_int(text: str) -> Optional[int]:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    boxes = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxes:
        nums = re.findall(r"-?\d+", boxes[-1].replace(",", ""))
        if nums:
            return int(nums[-1])
    for line in reversed(text.strip().splitlines()):
        nums = re.findall(r"-?\d+", line.replace(",", ""))
        if nums:
            return int(nums[-1])
    return None


def _parse_gold_int(raw: object) -> int:
    s = str(raw).replace(",", "").strip()
    m = re.search(r"-?\d+", s)
    if not m:
        raise ValueError(f"Could not parse integer gold answer from {raw!r}")
    return int(m.group(0))


def _load_aime_probs(dataset_name: str, split: str):
    from datasets import load_dataset
    if dataset_name == "opencompass/AIME2025":
        probs = []
        for sub in ("AIME2025-I", "AIME2025-II"):
            ds = load_dataset(dataset_name, sub, split="test")
            for row in ds:
                probs.append((row["question"], _parse_gold_int(row["answer"])))
    else:
        ds = load_dataset(dataset_name, split=split)
        q_key = "problem" if "problem" in ds.column_names else "question"
        probs = [(row[q_key], _parse_gold_int(row["answer"])) for row in ds]
    return probs


def run_aime(
    eng: DEQBenchEngine,
    key: str,
    dataset_name: str,
    split: str,
    max_tokens: int,
    cache: dict,
    out_path: Path,
    K_max: int,
    exit_conf: float,
    batch_size: int = 5,
) -> None:
    if key in cache and not cache[key].get("in_progress"):
        print(f"=== {key}: cached {cache[key]['correct']}/{cache[key]['total']}, skipping ===", flush=True)
        return
    probs = _load_aime_probs(dataset_name, split)
    details: List[dict] = list(cache.get(key, {}).get("details", [])) if cache.get(key, {}).get("in_progress") else []
    done_idx = {d["idx"] for d in details}
    pending_jobs = [
        (i, q + "\n\nSolve carefully and put your final integer answer inside \\boxed{}.", 202601 + i)
        for i, (q, _) in enumerate(probs)
        if i not in done_idx
    ]
    print(
        f"\n=== {key}: {len(probs)} problems (thinking, max_tokens={max_tokens}, batch={batch_size}, resumed={len(done_idx)}) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    total_toks = sum(d["completion_tokens"] for d in details)
    session_toks = 0
    gold_map = {i: gold for i, (_, gold) in enumerate(probs)}

    def _on_done(res: Tuple[int, str, int, float, dict]) -> None:
        nonlocal total_toks, session_toks
        i, txt, ntok, dt, meta = res
        gold = gold_map[i]
        pred = _extract_boxed_int(txt)
        ok = pred == gold
        total_toks += ntok
        session_toks += ntok
        details.append(
            {
                "idx": i,
                "gold": gold,
                "pred": pred,
                "ok": bool(ok),
                "completion_tokens": ntok,
                "exit_rate": meta["exit_rate"],
                "s": round(dt, 1),
            }
        )
        details.sort(key=lambda d: d["idx"])
        correct = sum(1 for d in details if d["ok"])
        elapsed = time.perf_counter() - t0
        cache[key] = {
            "correct": correct,
            "total": len(probs),
            "acc": correct / len(probs),
            "in_progress": True,
            "details": details,
            "total_completion_tokens": total_toks,
            "elapsed_s": round(elapsed, 1),
            "agg_tok_s": round(session_toks / max(1, elapsed), 1),
        }
        out_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        print(
            f"  {key} [done {len(details)}/{len(probs)} | #{i+1}] pred={pred} gold={gold} ok={ok} | {ntok} tok "
            f"(ex={meta['exit_rate']*100:.0f}%) | running {correct}/{len(details)} | {session_toks/max(1,elapsed):.1f} agg tok/s | {elapsed/60:.1f}m",
            flush=True,
        )

    if batch_size > 1:
        eng.generate_chat_continuous_batch(
            pending_jobs,
            enable_thinking=True,
            max_new=max_tokens,
            temperature=0.6,
            top_p=0.95,
            K_max=K_max,
            exit_conf=exit_conf,
            batch_size=batch_size,
            on_complete=_on_done,
        )
    else:
        for i, prompt, seed in pending_jobs:
            torch.manual_seed(seed)
            txt, ntok, dt, meta = eng.generate_chat(prompt, True, max_tokens, 0.6, 0.95, K_max=K_max, exit_conf=exit_conf)
            _on_done((i, txt, ntok, dt, meta))

    correct = sum(1 for d in details if d["ok"])
    elapsed = time.perf_counter() - t0
    cache[key] = {
        "correct": correct,
        "total": len(probs),
        "acc": correct / len(probs),
        "total_completion_tokens": total_toks,
        "elapsed_s": round(elapsed, 1),
        "agg_tok_s": round(session_toks / max(1, elapsed), 1),
        "details": details,
    }
    out_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    print(
        f"  {key}: {correct}/{len(probs)} ({correct/len(probs)*100:.2f}%) | {total_toks:,} tok in {elapsed:.1f}s "
        f"({session_toks/max(1,elapsed):.1f} agg tok/s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Local merged checkpoint dir (contains config.json, safetensors, deq_extras.pt)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--is-base", action="store_true", help="Run as stock 44-KV 2-loop base instead of 22-KV DEQ")
    ap.add_argument("--k-max", type=int, default=2)
    ap.add_argument("--exit-conf", type=float, default=0.95, help="Adaptive K=1 exit threshold (0.0 for fixed K)")
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--suites", default="schema,ruler")
    ap.add_argument("--ruler-lengths", default="32,64,128")
    ap.add_argument("--ruler-trials", type=int, default=3)
    ap.add_argument("--aime-max-tokens", type=int, default=24576)
    ap.add_argument("--aime-batch", type=int, default=5)
    ap.add_argument("--no-flash-attn", action="store_true", help="Disable flash_attn_with_kvcache and use PyTorch SDPA")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    cache.update(
        {
            "model": args.label,
            "ckpt": str(ckpt),
            "is_deq": not args.is_base,
            "k_max": args.k_max,
            "exit_conf": args.exit_conf,
        }
    )

    eng = DEQBenchEngine(ckpt, is_deq=not args.is_base, use_flash_attn=not args.no_flash_attn)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    for s in suites:
        if s == "schema":
            run_schema(eng, cache, out_path, K_max=args.k_max, exit_conf=args.exit_conf)
        elif s == "ruler":
            run_ruler(
                eng,
                [int(x) for x in args.ruler_lengths.split(",")],
                args.ruler_trials,
                cache,
                out_path,
                K_max=args.k_max,
                exit_conf=args.exit_conf,
                prefill_chunk=args.prefill_chunk,
            )
        elif s == "aime_2024":
            run_aime(eng, "aime_2024", "HuggingFaceH4/aime_2024", "train", args.aime_max_tokens, cache, out_path, args.k_max, args.exit_conf, args.aime_batch)
        elif s == "aime_2025":
            run_aime(eng, "aime_2025", "opencompass/AIME2025", "test", args.aime_max_tokens, cache, out_path, args.k_max, args.exit_conf, args.aime_batch)
        elif s == "aime_2026":
            run_aime(eng, "aime_2026", "MathArena/aime_2026", "train", args.aime_max_tokens, cache, out_path, args.k_max, args.exit_conf, args.aime_batch)
        else:
            raise ValueError(f"unknown suite {s}")
    print(f"[bench] DONE {args.label} suites={suites} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
