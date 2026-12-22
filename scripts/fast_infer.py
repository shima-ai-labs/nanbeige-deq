"""High-speed exact-BF16 inference engine for Nanbeige-DEQ (v14) & Stock 44-KV Base on 8GB GPUs.

Optimizations (100% lossless BF16 on all 22 transformer layers):
  1. Fused QKV (`qkv_proj`) and fused Gate+Up (`gate_up_proj`): 7 -> 4 GEMMs per layer.
  2. Native `F.rms_norm` + single shared precomputed RoPE table (2 MB vs 44x per-token recompute).
  3. Pre-allocated static KV ring buffer (`index_copy_`) + native `enable_gqa=True` SDPA (zero `torch.cat`, zero `repeat_kv`).
  4. CUDA Graph capture for the entire 22-layer decode pass + `lm_head` (eliminates Python/Windows WDDM launch overhead).
  5. L2-cache-tiled INT8 `lm_head` (2048-row tiles = 12 MB < 32 MB Ada L2) + fused argmax/confidence (eliminates double `lm_head` on K=1 exit!).
  6. Parallel prefill for prompts.
"""

from __future__ import annotations

import gc
import json
import struct
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


_ST_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}


class FastTok:
    SYS_PROMPT = "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。"

    def __init__(self, model_dir: Path):
        self._tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.eos_token_id = int(self._tok.token_to_id("<|im_end|>"))

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return int(self._tok.token_to_id(tok_str))

    def encode_ids(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def format_chat_ids(self, prompt: str, enable_thinking: bool = True) -> list[int]:
        tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        s = (
            f"<|im_start|>system\n{self.SYS_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n{tail}"
        )
        return self.encode_ids(s)


class _L2TiledInt8Head(nn.Module):
    """Per-row INT8 lm_head tiled to fit inside Ada Lovelace 32 MB L2 cache (zero VRAM writeback!)."""

    def __init__(self, q_gpu: torch.Tensor, s_gpu: torch.Tensor, tile_rows: int = 2048):
        super().__init__()
        self.tile_rows = tile_rows
        self.vocab_size = int(q_gpu.shape[0])
        self.register_buffer("w_q", q_gpu)
        self.register_buffer("scale", s_gpu)

    @classmethod
    def from_safetensors_slice(
        cls, path: Path, data_offset: int, shape: list[int], dtype: torch.dtype, device: torch.device, tile_rows: int = 2048
    ) -> "_L2TiledInt8Head":
        n, d = int(shape[0]), int(shape[1])
        elem_b = torch.empty((), dtype=dtype).element_size()
        row_b = d * elem_b
        q_gpu = torch.empty((n, d), dtype=torch.int8, device=device)
        s_gpu = torch.empty((n,), dtype=torch.bfloat16, device=device)
        chunk_rows = 16384
        with open(path, "rb") as fh:
            for s in range(0, n, chunk_rows):
                e = min(s + chunk_rows, n)
                fh.seek(data_offset + s * row_b)
                raw = bytearray((e - s) * row_b)
                fh.readinto(raw)
                wf = torch.frombuffer(raw, dtype=dtype).view(e - s, d).to(device=device, dtype=torch.float32)
                sc = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                q_gpu[s:e] = (wf / sc).round().clamp(-127, 127).to(torch.int8)
                s_gpu[s:e] = sc.squeeze(-1).to(torch.bfloat16)
                del raw, wf, sc
        return cls(q_gpu, s_gpu, tile_rows=tile_rows)

    def forward_logits_1tok(self, x: torch.Tensor, out_buf: torch.Tensor) -> torch.Tensor:
        """Compute [1, vocab] float32 logits into preallocated out_buf using L2-resident tiles."""
        xb = x.view(1, -1).to(torch.bfloat16)
        n = self.vocab_size
        t = self.tile_rows
        for s in range(0, n, t):
            e = min(s + t, n)
            w_tile = self.w_q[s:e].to(torch.bfloat16)
            out_buf[:, s:e] = (F.linear(xb, w_tile) * self.scale[s:e]).float()
        return out_buf


class _DiskEmbed:
    """Zero-RAM on-demand token embedding reader with pinned CPU row cache."""

    def __init__(self, path: Path, data_offset: int, hidden_size: int, dtype: torch.dtype, device: torch.device):
        self._fh = open(path, "rb")
        self._base = data_offset
        self._d = hidden_size
        self._dtype = dtype
        self._row_b = hidden_size * torch.empty((), dtype=dtype).element_size()
        self._dev = device
        self._cache: dict[int, torch.Tensor] = {}

    def get_row_gpu(self, tid: int, dst: torch.Tensor) -> None:
        t = self._cache.get(tid)
        if t is None:
            self._fh.seek(self._base + tid * self._row_b)
            raw = bytearray(self._row_b)
            self._fh.readinto(raw)
            t = torch.frombuffer(raw, dtype=self._dtype).clone().to(dtype=torch.bfloat16)
            if len(self._cache) < 32768:
                self._cache[tid] = t
        dst.copy_(t.view(1, 1, self._d), non_blocking=True)

    def get_seq_gpu(self, ids: list[int]) -> torch.Tensor:
        rows = []
        for tid in ids:
            t = self._cache.get(tid)
            if t is None:
                self._fh.seek(self._base + tid * self._row_b)
                raw = bytearray(self._row_b)
                self._fh.readinto(raw)
                t = torch.frombuffer(raw, dtype=self._dtype).clone().to(dtype=torch.bfloat16)
                if len(self._cache) < 32768:
                    self._cache[tid] = t
            rows.append(t)
        return torch.stack(rows, dim=0).unsqueeze(0).to(self._dev, non_blocking=True)

    def close(self) -> None:
        self._fh.close()


class _FusedLayer:
    __slots__ = ("ln1_w", "ln2_w", "qkv_w", "o_w", "gu_w", "down_w")

    def __init__(self) -> None:
        self.ln1_w: torch.Tensor
        self.ln2_w: torch.Tensor
        self.qkv_w: torch.Tensor
        self.o_w: torch.Tensor
        self.gu_w: torch.Tensor
        self.down_w: torch.Tensor


def _apply_rope_inline(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    half = q.shape[-1] // 2
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    q_rot = torch.cat((-q2, q1), dim=-1)
    k_rot = torch.cat((-k2, k1), dim=-1)
    return q * cos + q_rot * sin, k * cos + k_rot * sin


class FastNanbeigeEngine:
    """Unified CUDA-Graph-accelerated exact-BF16 engine for both DEQ (22-KV) and Stock Base (44-KV)."""

    def __init__(
        self,
        model_dir: Path,
        is_deq: bool,
        max_seq: int = 2560,
        device: str = "cuda",
        use_cuda_graph: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.is_deq = is_deq
        self.max_seq = max_seq
        self.use_cuda_graph = use_cuda_graph and self.device.type == "cuda"
        self.tok = FastTok(model_dir)
        raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.cfg = SimpleNamespace(**raw_cfg)

        self.n_layers = int(self.cfg.num_hidden_layers)
        self.d = int(self.cfg.hidden_size)
        self.n_heads = int(self.cfg.num_attention_heads)
        self.n_kv_heads = int(self.cfg.num_key_value_heads)
        self.head_dim = int(self.cfg.head_dim)
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.eps = float(self.cfg.rms_norm_eps)
        self.num_loops = int(getattr(self.cfg, "num_loops", 2))

        # Stream safetensors & immediately fuse QKV / Gate+Up per layer (minimal RAM & VRAM)
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(idx.values()))

        # Map key -> (shard_path, data_offset, shape, dtype)
        locs: dict[str, tuple[Path, int, list[int], torch.dtype]] = {}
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

        # Load lm_head (INT8 L2-tiled) & embed (disk-cached)
        lm_sp, lm_off, lm_sh, lm_dt = locs["lm_head.weight"]
        self.lm_head = _L2TiledInt8Head.from_safetensors_slice(lm_sp, lm_off, lm_sh, lm_dt, self.device, tile_rows=2048)

        em_sp, em_off, em_sh, em_dt = locs["model.embed_tokens.weight"]
        self.embed = _DiskEmbed(em_sp, em_off, int(em_sh[1]), em_dt, self.device)
        self.norm_w = _read_gpu("model.norm.weight")

        # Load & fuse each layer
        self.layers: list[_FusedLayer] = []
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

        # DEQ extras if applicable
        self.u_proj: Optional[nn.Module] = None
        self.init_proj: Optional[nn.Module] = None
        self.beta_bf16: Optional[torch.Tensor] = None
        self.one_minus_beta_bf16: Optional[torch.Tensor] = None
        self.kv_commit_loop = 1
        if is_deq:
            deq_cfg = json.loads((model_dir / "deq_config.json").read_text(encoding="utf-8"))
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

        # Precomputed shared RoPE table [max_seq, head_dim] (2 MB!)
        inv_freq = 1.0 / (float(self.cfg.rope_theta) ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=self.device).float() / self.head_dim))
        t_pos = torch.arange(max_seq, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t_pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_tab = emb.cos().to(torch.bfloat16).contiguous()
        self.sin_tab = emb.sin().to(torch.bfloat16).contiguous()

        # Pre-allocated static KV cache: 22 slots for DEQ, 44 slots for Base
        n_kv_slots = self.n_layers if is_deq else (self.n_layers * self.num_loops)
        self.k_buf = torch.zeros((n_kv_slots, 1, self.n_kv_heads, max_seq, self.head_dim), dtype=torch.bfloat16, device=self.device)
        self.v_buf = torch.zeros((n_kv_slots, 1, self.n_kv_heads, max_seq, self.head_dim), dtype=torch.bfloat16, device=self.device)

        # Static graph I/O buffers
        self.s_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.s_mask = torch.zeros((1, 1, 1, max_seq), dtype=torch.bool, device=self.device)
        self.s_h_in = torch.zeros((1, 1, self.d), dtype=torch.bfloat16, device=self.device)
        self.s_x_in = torch.zeros((1, 1, self.d), dtype=torch.bfloat16, device=self.device)
        self.s_ux = torch.zeros((1, 1, self.d), dtype=torch.bfloat16, device=self.device)
        self.s_h_out = torch.zeros((1, 1, self.d), dtype=torch.bfloat16, device=self.device)
        self.s_logits = torch.zeros((1, self.lm_head.vocab_size), dtype=torch.float32, device=self.device)
        self.s_tok_id = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.s_conf = torch.zeros((1,), dtype=torch.float32, device=self.device)

        self._graphs: dict[str, torch.cuda.CUDAGraph] = {}
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            if self.use_cuda_graph:
                self._capture_graphs()
            torch.cuda.synchronize()
            alloc_gb = torch.cuda.memory_allocated(self.device) / (1024**3)
            free_b, total_b = torch.cuda.mem_get_info(self.device)
            kind = "DEQ-22KV" if is_deq else "BASE-44KV"
            print(
                f"[fast-load] {model_dir.name} ({kind}, max_seq={max_seq}, graph={self.use_cuda_graph}): "
                f"alloc={alloc_gb:.2f} GB, free={free_b/(1024**3):.2f}/{total_b/(1024**3):.2f} GB",
                flush=True,
            )

    def _run_22l_decode_body(self, kv_offset: int) -> torch.Tensor:
        h = self.s_h_in
        cos = self.cos_tab.index_select(0, self.s_pos).view(1, 1, 1, self.head_dim)
        sin = self.sin_tab.index_select(0, self.s_pos).view(1, 1, 1, self.head_dim)
        pos_idx = self.s_pos
        mask = self.s_mask
        for i, layer in enumerate(self.layers):
            residual = h
            hn = F.rms_norm(h, (self.d,), layer.ln1_w, self.eps)
            qkv = F.linear(hn, layer.qkv_w)
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q.view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(1, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(1, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = _apply_rope_inline(q, k, cos, sin)
            slot = kv_offset + i
            self.k_buf[slot].index_copy_(2, pos_idx, k)
            self.v_buf[slot].index_copy_(2, pos_idx, v)
            out = F.scaled_dot_product_attention(
                q, self.k_buf[slot], self.v_buf[slot], attn_mask=mask, is_causal=False, enable_gqa=True
            )
            out = out.transpose(1, 2).contiguous().view(1, 1, self.q_dim)
            h = residual + F.linear(out, layer.o_w)
            hn2 = F.rms_norm(h, (self.d,), layer.ln2_w, self.eps)
            gu = F.linear(hn2, layer.gu_w)
            g, u = gu.chunk(2, dim=-1)
            h = h + F.linear(F.silu(g) * u, layer.down_w)
        return h

    def _run_deq_step_body(self) -> None:
        h = self._run_22l_decode_body(0)
        cand = F.rms_norm(h + self.s_ux, (self.d,), self.norm_w, self.eps)
        self.s_h_out.copy_(self.one_minus_beta_bf16 * self.s_h_in + self.beta_bf16 * cand)

    def _run_base_2loop_body(self) -> None:
        # Loop 0 -> KV slots 0..21
        h0 = self._run_22l_decode_body(0)
        self.s_h_in.copy_(F.rms_norm(h0, (self.d,), self.norm_w, self.eps))
        # Loop 1 -> KV slots 22..43
        h1 = self._run_22l_decode_body(self.n_layers)
        self.s_h_out.copy_(F.rms_norm(h1, (self.d,), self.norm_w, self.eps))

    def _run_lm_head_argmax_conf(self) -> None:
        lg = self.lm_head.forward_logits_1tok(self.s_h_out, self.s_logits)
        max_v, idx = lg.max(dim=-1)
        lse = torch.logsumexp(lg, dim=-1)
        self.s_tok_id.copy_(idx)
        self.s_conf.copy_(torch.exp(max_v - lse))

    @torch.no_grad()
    def _capture_graphs(self) -> None:
        self.s_mask.zero_()
        self.s_mask[0, 0, 0, 0] = True
        self.s_pos.zero_()

        # Warmup on side stream before capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                if self.is_deq:
                    self._run_deq_step_body()
                else:
                    self._run_base_2loop_body()
                self._run_lm_head_argmax_conf()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g_body = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_body):
            if self.is_deq:
                self._run_deq_step_body()
            else:
                self._run_base_2loop_body()
        self._graphs["body"] = g_body

        g_head = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_head):
            self._run_lm_head_argmax_conf()
        self._graphs["head"] = g_head

        # Clean up warmup garbage in KV cache
        self.k_buf.zero_()
        self.v_buf.zero_()
        self.s_mask.zero_()
        torch.cuda.synchronize()

    def _prefill_22l_parallel(self, h: torch.Tensor, kv_offset: int, plen: int) -> torch.Tensor:
        cos = self.cos_tab[:plen].view(1, 1, plen, self.head_dim)
        sin = self.sin_tab[:plen].view(1, 1, plen, self.head_dim)
        for i, layer in enumerate(self.layers):
            residual = h
            hn = F.rms_norm(h, (self.d,), layer.ln1_w, self.eps)
            qkv = F.linear(hn, layer.qkv_w)
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q.view(1, plen, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(1, plen, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(1, plen, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = _apply_rope_inline(q, k, cos, sin)
            slot = kv_offset + i
            self.k_buf[slot, :, :, :plen, :].copy_(k)
            self.v_buf[slot, :, :, :plen, :].copy_(v)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            out = out.transpose(1, 2).contiguous().view(1, plen, self.q_dim)
            h = residual + F.linear(out, layer.o_w)
            hn2 = F.rms_norm(h, (self.d,), layer.ln2_w, self.eps)
            gu = F.linear(hn2, layer.gu_w)
            g, u = gu.chunk(2, dim=-1)
            h = h + F.linear(F.silu(g) * u, layer.down_w)
        return h

    def _eval_head(self) -> tuple[int, float]:
        if "head" in self._graphs:
            self._graphs["head"].replay()
        else:
            self._run_lm_head_argmax_conf()
        return int(self.s_tok_id.item()), float(self.s_conf.item())

    def _deq_prepare_tok(self, tid: int, pos_val: int) -> None:
        self.embed.get_row_gpu(tid, self.s_x_in)
        self.s_pos.fill_(pos_val)
        self.s_mask[0, 0, 0, pos_val] = True
        xf = self.s_x_in.float()
        self.s_ux.copy_(self.u_proj(xf).to(torch.bfloat16))
        if self.init_proj is not None:
            self.s_h_in.copy_(self.s_x_in + self.init_proj(xf).to(torch.bfloat16))
        else:
            self.s_h_in.copy_(self.s_x_in)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        eos_ids: set[int],
        max_new_tokens: int = 512,
        K_max: int = 2,
        exit_conf: float = 0.95,
        seq_prefill_deq: bool = False,
    ) -> dict:
        plen = len(prompt_ids)
        assert plen + max_new_tokens <= self.max_seq, f"plen+max_new={plen+max_new_tokens} > max_seq={self.max_seq}"
        self.s_mask.zero_()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t_pre0 = time.perf_counter()

        if not self.is_deq:
            # Exact parallel 2-loop prefill for Stock 44-KV Base
            h = self.embed.get_seq_gpu(prompt_ids)
            h = F.rms_norm(self._prefill_22l_parallel(h, 0, plen), (self.d,), self.norm_w, self.eps)
            h = F.rms_norm(self._prefill_22l_parallel(h, self.n_layers, plen), (self.d,), self.norm_w, self.eps)
            self.s_mask[0, 0, 0, :plen] = True
            self.s_h_out.copy_(h[:, -1:, :])
            nxt_tid, _ = self._eval_head()
        elif seq_prefill_deq:
            # Exact sequential adaptive prefill (100% bit-identical to ar_step_token_adaptive)
            nxt_tid = 0
            for t, pid in enumerate(prompt_ids):
                self._deq_prepare_tok(pid, t)
                if "body" in self._graphs:
                    self._graphs["body"].replay()
                else:
                    self._run_deq_step_body()
                if K_max > 1 and exit_conf > 0.0:
                    tid1, conf1 = self._eval_head()
                    if conf1 >= exit_conf:
                        nxt_tid = tid1
                        continue
                if K_max >= 2:
                    self.s_h_in.copy_(self.s_h_out)
                    if "body" in self._graphs:
                        self._graphs["body"].replay()
                    else:
                        self._run_deq_step_body()
                    if t == plen - 1:
                        nxt_tid, _ = self._eval_head()
                elif t == plen - 1:
                    nxt_tid, _ = self._eval_head()
        else:
            # Fast parallel K=2 prefill (matches DEQ training distribution: Loop 0 -> z_1, Loop 1 -> z_2 & commits KV(z_1))
            x = self.embed.get_seq_gpu(prompt_ids)
            xf = x.float()
            ux = self.u_proj(xf).to(torch.bfloat16)
            z = x + self.init_proj(xf).to(torch.bfloat16) if self.init_proj is not None else x
            for _ in range(min(2, K_max)):
                h = self._prefill_22l_parallel(z, 0, plen)
                cand = F.rms_norm(h + ux, (self.d,), self.norm_w, self.eps)
                z = self.one_minus_beta_bf16 * z + self.beta_bf16 * cand
            self.s_mask[0, 0, 0, :plen] = True
            self.s_h_out.copy_(z[:, -1:, :])
            nxt_tid, _ = self._eval_head()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_pre = time.perf_counter() - t_pre0

        gen_ids: list[int] = []
        gen_ks: list[int] = []
        t_gen0 = time.perf_counter()

        for step in range(max_new_tokens):
            if nxt_tid in eos_ids:
                break
            gen_ids.append(nxt_tid)
            pos_val = plen + step

            if not self.is_deq:
                self.embed.get_row_gpu(nxt_tid, self.s_h_in)
                self.s_pos.fill_(pos_val)
                self.s_mask[0, 0, 0, pos_val] = True
                if "body" in self._graphs:
                    self._graphs["body"].replay()
                else:
                    self._run_base_2loop_body()
                nxt_tid, _ = self._eval_head()
                gen_ks.append(2)
            else:
                self._deq_prepare_tok(nxt_tid, pos_val)
                # Loop 0 (commits KV(z_0) into slot pos_val)
                if "body" in self._graphs:
                    self._graphs["body"].replay()
                else:
                    self._run_deq_step_body()
                if K_max > 1 and exit_conf > 0.0:
                    tid1, conf1 = self._eval_head()
                    if conf1 >= exit_conf:
                        # Early exit at K=1! KV(z_0) already committed & nxt_tid already computed!
                        nxt_tid = tid1
                        gen_ks.append(1)
                        continue
                # Loop 1 (overwrites slot pos_val with KV(z_1), attends over 0..pos_val!)
                if K_max >= 2:
                    self.s_h_in.copy_(self.s_h_out)
                    if "body" in self._graphs:
                        self._graphs["body"].replay()
                    else:
                        self._run_deq_step_body()
                nxt_tid, _ = self._eval_head()
                gen_ks.append(min(2, K_max))

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_gen = time.perf_counter() - t_gen0
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if self.device.type == "cuda" else 0.0

        ex_rate = sum(1 for k in gen_ks if k == 1) / max(1, len(gen_ks))
        avg_k = sum(gen_ks) / max(1, len(gen_ks))
        return {
            "prompt_len": plen,
            "gen_ids": gen_ids,
            "gen_tokens": len(gen_ids),
            "exit_rate": round(ex_rate, 4),
            "avg_k": round(avg_k, 3),
            "prefill_s": round(t_pre, 3),
            "gen_s": round(t_gen, 3),
            "tok_s": round(len(gen_ids) / max(1e-6, t_gen), 2),
            "peak_vram_gb": round(peak_gb, 3),
        }

    def close(self) -> None:
        self.embed.close()
        self._graphs.clear()
        del self.layers, self.k_buf, self.v_buf, self.lm_head
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
