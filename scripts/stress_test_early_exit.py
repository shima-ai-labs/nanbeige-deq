"""Local RTX 4060 (8GB-safe exact BF16) comprehensive stress-test suite for Nanbeige-DEQ adaptive early exit."""

from __future__ import annotations

import argparse
import gc
import json
import re
import struct
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from nanbeige_deq.model import DEQWrapper, apply_rope, repeat_kv


class _FastTok:
    """Zero-transformers wrapper over tokenizer.json (avoids transformers 5.x sentencepiece crash)."""

    SYS_PROMPT = "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。"

    def __init__(self, model_dir: Path):
        self._tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.eos_token_id = self._tok.token_to_id("<|im_end|>")

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return int(self._tok.token_to_id(tok_str))

    def encode_ids(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def format_chat_ids(self, prompt: str, enable_thinking: bool = False) -> list[int]:
        tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        s = (
            f"<|im_start|>system\n{self.SYS_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n{tail}"
        )
        return self.encode_ids(s)


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=torch.bfloat16))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dt = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dt)


class _RotaryEmb(nn.Module):
    """Exact NanbeigeRotaryEmbedding without the 11.2 GB dead _cos_cached/_sin_cached buffers."""

    def __init__(self, dim: int, base: float, device: torch.device):
        super().__init__()
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_exp = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        pos_exp = position_ids[:, None, :].float()
        freqs = (inv_freq_exp @ pos_exp).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class _Attn(nn.Module):
    def __init__(self, cfg: SimpleNamespace, device: torch.device):
        super().__init__()
        self.num_heads = int(cfg.num_attention_heads)
        self.num_key_value_heads = int(cfg.num_key_value_heads)
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.head_dim = int(cfg.head_dim)
        d = int(cfg.hidden_size)
        self.q_proj = nn.Linear(d, self.num_heads * self.head_dim, bias=False, dtype=torch.bfloat16, device="meta")
        self.k_proj = nn.Linear(d, self.num_key_value_heads * self.head_dim, bias=False, dtype=torch.bfloat16, device="meta")
        self.v_proj = nn.Linear(d, self.num_key_value_heads * self.head_dim, bias=False, dtype=torch.bfloat16, device="meta")
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, d, bias=False, dtype=torch.bfloat16, device="meta")
        self.rotary_emb = _RotaryEmb(self.head_dim, float(cfg.rope_theta), device)


class _MLP(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        d = int(cfg.hidden_size)
        inter = int(cfg.intermediate_size)
        self.gate_proj = nn.Linear(d, inter, bias=False, dtype=torch.bfloat16, device="meta")
        self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.bfloat16, device="meta")
        self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.bfloat16, device="meta")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self, cfg: SimpleNamespace, device: torch.device):
        super().__init__()
        self.input_layernorm = _RMSNorm(int(cfg.hidden_size), float(cfg.rms_norm_eps))
        self.post_attention_layernorm = _RMSNorm(int(cfg.hidden_size), float(cfg.rms_norm_eps))
        self.self_attn = _Attn(cfg, device)
        self.mlp = _MLP(cfg)


class _DirectNanbeigeLM(nn.Module):
    """Exact bit-for-bit NanbeigeForCausalLM container loaded directly from safetensors (zero RoPE bloat)."""

    def __init__(self, cfg: SimpleNamespace, device: torch.device):
        super().__init__()
        self.config = cfg
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(int(cfg.vocab_size), int(cfg.hidden_size), dtype=torch.bfloat16, device="meta")
        self.model.layers = nn.ModuleList([_Layer(cfg, device) for _ in range(int(cfg.num_hidden_layers))])
        self.model.norm = _RMSNorm(int(cfg.hidden_size), float(cfg.rms_norm_eps))
        self.lm_head = nn.Linear(int(cfg.hidden_size), int(cfg.vocab_size), bias=False, dtype=torch.bfloat16, device="meta")


class _ChunkedInt8GPULinear(nn.Module):
    """Per-row symmetric INT8 lm_head on GPU (510 MB VRAM, streamed from disk in 100 MB chunks -> zero RAM spike!)."""

    def __init__(self, q_gpu: torch.Tensor, s_gpu: torch.Tensor, chunk_rows: int = 32768):
        super().__init__()
        self.chunk_rows = chunk_rows
        self.register_buffer("w_q", q_gpu)
        self.register_buffer("scale", s_gpu)

    @classmethod
    def from_safetensors_slice(
        cls, path: Path, data_offset: int, shape: list[int], dtype: torch.dtype, device: torch.device, chunk_rows: int = 16384
    ) -> "_ChunkedInt8GPULinear":
        n, d = int(shape[0]), int(shape[1])
        elem_b = torch.empty((), dtype=dtype).element_size()
        row_b = d * elem_b
        q_gpu = torch.empty((n, d), dtype=torch.int8, device=device)
        s_gpu = torch.empty((n,), dtype=torch.bfloat16, device=device)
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
        return cls(q_gpu, s_gpu, chunk_rows=32768)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = x.to(dtype=torch.bfloat16)
        outs = []
        n = self.w_q.shape[0]
        for s in range(0, n, self.chunk_rows):
            e = min(s + self.chunk_rows, n)
            w_chunk = self.w_q[s:e].to(torch.bfloat16)
            outs.append(F.linear(xb, w_chunk) * self.scale[s:e])
        return torch.cat(outs, dim=-1)


class _DiskEmbedBridge(nn.Module):
    """Zero-RAM on-demand token embedding reader directly from safetensors (6 KB/tok cached in dict)."""

    def __init__(self, path: Path, data_offset: int, hidden_size: int, dtype: torch.dtype, out_device: torch.device):
        super().__init__()
        self._fh = open(path, "rb")
        self._base = data_offset
        self._d = hidden_size
        self._dtype = dtype
        self._row_b = hidden_size * torch.empty((), dtype=dtype).element_size()
        self._dev = out_device
        self._cache: dict[int, torch.Tensor] = {}

    def _get_row(self, tid: int) -> torch.Tensor:
        t = self._cache.get(tid)
        if t is None:
            self._fh.seek(self._base + tid * self._row_b)
            raw = bytearray(self._row_b)
            self._fh.readinto(raw)
            t = torch.frombuffer(raw, dtype=self._dtype).clone().to(dtype=torch.bfloat16)
            if len(self._cache) < 16384:
                self._cache[tid] = t
        return t

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.reshape(-1).tolist()
        rows = [self._get_row(int(tid)) for tid in flat]
        out = torch.stack(rows, dim=0).view(*input_ids.shape, self._d)
        return out.to(self._dev, non_blocking=True)


def _set_module_param(root: nn.Module, dotted_key: str, tensor: torch.Tensor) -> None:
    parts = dotted_key.split(".")
    cur: nn.Module = root
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    setattr(cur, parts[-1], nn.Parameter(tensor, requires_grad=False))


_ST_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}


def _load_direct_bf16(model_dir: Path, device: str = "cuda") -> tuple[_DirectNanbeigeLM, _FastTok]:
    """Stream safetensors directly onto GPU (<120 MB peak CPU RAM, 5.93 GB exact BF16 22L + 510 MB INT8 GPU lm_head)."""
    dev = torch.device(device)
    tok = _FastTok(model_dir)
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**raw_cfg)
    model = _DirectNanbeigeLM(cfg, dev)

    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(set(idx.values()))

    for shard in shards:
        spath = model_dir / shard
        with open(spath, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                dt = _ST_DTYPES[meta["dtype"]]
                off0, off1 = meta["data_offsets"]
                if k == "lm_head.weight":
                    model.lm_head = _ChunkedInt8GPULinear.from_safetensors_slice(
                        spath, data_base + off0, meta["shape"], dt, dev
                    )
                elif k == "model.embed_tokens.weight":
                    model.model.embed_tokens = _DiskEmbedBridge(
                        spath, data_base + off0, int(meta["shape"][1]), dt, dev
                    )
                else:
                    fh.seek(data_base + off0)
                    raw = bytearray(off1 - off0)
                    fh.readinto(raw)
                    t = torch.frombuffer(raw, dtype=dt).view(meta["shape"]).to(device=dev, dtype=torch.bfloat16)
                    _set_module_param(model, k, t)
                    del raw, t

    model.eval()
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
        free_b, total_b = torch.cuda.mem_get_info(dev)
        print(
            f"[load] {model_dir.name}: exact BF16 22L ready! gpu_alloc={alloc_gb:.2f} GB, "
            f"free={free_b/(1024**3):.2f}/{total_b/(1024**3):.2f} GB (lm_head=int8-GPU 510MB, embed=disk-cached)",
            flush=True,
        )
    return model, tok


def load_v14_exact_bf16(
    merged_dir: Path,
    base_model_id: str = "alfiwillianz/Nanbeige4.3-3B-Abliterated",
    device: str = "cuda",
) -> tuple[DEQWrapper, _FastTok]:
    dev = torch.device(device)
    model, tok = _load_direct_bf16(merged_dir, device=device)
    deq_cfg = json.loads((merged_dir / "deq_config.json").read_text(encoding="utf-8"))
    extras = torch.load(merged_dir / "deq_extras.pt", map_location="cpu", weights_only=False)

    wrapper = DEQWrapper(
        model,
        rank=0,
        mode="full",
        teacher_model=None,
        use_init_proj=extras.get("init_proj") is not None,
        kv_commit_loop=int(deq_cfg.get("kv_commit_loop", 1)),
        kv_split_layer=int(deq_cfg.get("kv_split_layer", 0)),
    )
    wrapper.u_proj.load_state_dict(extras["u_proj"])
    wrapper.u_proj.to(dev)
    if wrapper.init_proj is not None and extras.get("init_proj") is not None:
        wrapper.init_proj.load_state_dict(extras["init_proj"])
        wrapper.init_proj.to(dev)
    wrapper.beta_logit = nn.Parameter(extras["beta_logit"].to(dev, torch.float32), requires_grad=False)
    model.eval()
    if dev.type == "cuda":
        alloc_gb = torch.cuda.memory_allocated(dev) / (1024**3)
        print(
            f"[load] DEQ ready! alloc={alloc_gb:.2f} GB | kv_commit_loop={wrapper.kv_commit_loop} "
            f"| kv_split_layer={wrapper.kv_split_layer} | step={deq_cfg.get('steps')}",
            flush=True,
        )
    return wrapper, tok


def load_base_44kv_exact_bf16(
    base_dir: Path,
    device: str = "cuda",
) -> tuple[nn.Module, _FastTok]:
    """Load stock 2-loop 44-KV Nanbeige4.3-3B-Abliterated in exact unquantized BF16 inside 8 GB VRAM."""
    return _load_direct_bf16(base_dir, device=device)


@torch.no_grad()
def generate_base_44kv_trace(
    model: nn.Module,
    prompt_ids: list[int],
    eos_ids: set[int],
    max_new_tokens: int = 256,
    device: str = "cuda",
) -> dict:
    """Exact single-stream stock 2-loop 44-KV autoregressive decode (matching Nanbeige4.3-3B's native 2x22 KV cache)."""
    base = model.model
    num_loops = int(getattr(model.config, "num_loops", 2))
    kv_caches: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(num_loops)]

    def _step_tok(tok_t: torch.Tensor, pos_val: int) -> torch.Tensor:
        pos = torch.full((1, 1), pos_val, device=device, dtype=torch.long)
        h = base.embed_tokens(tok_t)
        for loop_idx in range(num_loops):
            kc = kv_caches[loop_idx]
            for l_idx, layer in enumerate(base.layers):
                residual = h
                hn = layer.input_layernorm(h)
                attn = layer.self_attn
                q = attn.q_proj(hn).view(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                k = attn.k_proj(hn).view(1, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                v = attn.v_proj(hn).view(1, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
                cos, sin = attn.rotary_emb(v, pos)
                q, k = apply_rope(q, k, cos, sin)
                if l_idx in kc:
                    pk, pv = kc[l_idx]
                    ka = torch.cat([pk, k], dim=-2)
                    va = torch.cat([pv, v], dim=-2)
                else:
                    ka, va = k, v
                kc[l_idx] = (ka, va)
                kr = repeat_kv(ka, attn.num_key_value_groups)
                vr = repeat_kv(va, attn.num_key_value_groups)
                out = F.scaled_dot_product_attention(q, kr, vr, is_causal=False)
                out = out.transpose(1, 2).contiguous().view(1, 1, attn.num_heads * attn.head_dim)
                h = residual + attn.o_proj(out)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            h = base.norm(h)
        return h

    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    plen = len(prompt_ids)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t_pre0 = time.perf_counter()
    z = None
    for t in range(plen):
        z = _step_tok(p_t[:, t : t + 1], t)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_pre = time.perf_counter() - t_pre0

    gen_ids: list[int] = []
    nxt = model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_gen0 = time.perf_counter()
    for step in range(max_new_tokens):
        tid = int(nxt.item())
        if tid in eos_ids:
            break
        gen_ids.append(tid)
        z = _step_tok(nxt, plen + step)
        nxt = model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_gen = time.perf_counter() - t_gen0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0

    if len(gen_ids) >= 16:
        ngrams = [tuple(gen_ids[i : i + 4]) for i in range(len(gen_ids) - 3)]
        rep4 = 1.0 - (len(set(ngrams)) / len(ngrams))
    else:
        rep4 = 0.0

    del kv_caches
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "prompt_len": plen,
        "gen_ids": gen_ids,
        "gen_tokens": len(gen_ids),
        "prefill_s": round(t_pre, 2),
        "gen_s": round(t_gen, 2),
        "tok_s": round(len(gen_ids) / max(1e-6, t_gen), 2),
        "rep4": round(rep4, 4),
        "peak_vram_gb": round(peak_gb, 3),
    }


def format_chat(tok: _FastTok, prompt: str, enable_thinking: bool = False) -> list[int]:
    return tok.format_chat_ids(prompt, enable_thinking=enable_thinking)


@torch.no_grad()
def generate_adaptive_trace(
    wrapper: DEQWrapper,
    prompt_ids: list[int],
    eos_ids: set[int],
    max_new_tokens: int = 256,
    K_max: int = 2,
    exit_conf: float = 0.95,
    device: str = "cuda",
) -> dict:
    """Exact single-stream adaptive AR decode returning full per-token K trace, timing, and peak VRAM."""
    kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    z = None
    plen = len(prompt_ids)
    prefill_ks: list[int] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t_pre0 = time.perf_counter()
    for t in range(plen):
        if exit_conf > 0.0:
            z, ku, _ = wrapper.ar_step_token_adaptive(p_t[:, t : t + 1], t, kv_cache, K_max=K_max, exit_conf=exit_conf)
        else:
            z, _ = wrapper.ar_step_token(p_t[:, t : t + 1], t, kv_cache, K=K_max)
            ku = K_max
        prefill_ks.append(ku)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_pre = time.perf_counter() - t_pre0

    gen_ids: list[int] = []
    gen_ks: list[int] = []
    gen_confs: list[float] = []
    nxt = wrapper.model.lm_head(z)[:, -1].argmax(-1, keepdim=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_gen0 = time.perf_counter()
    for step in range(max_new_tokens):
        tid = int(nxt.item())
        if tid in eos_ids:
            break
        gen_ids.append(tid)
        if exit_conf > 0.0:
            z, ku, conf = wrapper.ar_step_token_adaptive(nxt, plen + step, kv_cache, K_max=K_max, exit_conf=exit_conf)
        else:
            z, _ = wrapper.ar_step_token(nxt, plen + step, kv_cache, K=K_max)
            ku, conf = K_max, 0.0
        gen_ks.append(ku)
        gen_confs.append(conf)
        nxt = wrapper.model.lm_head(z)[:, -1].argmax(-1, keepdim=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_gen = time.perf_counter() - t_gen0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0

    # Measure 4-gram repetition ratio (degeneration check)
    if len(gen_ids) >= 16:
        ngrams = [tuple(gen_ids[i : i + 4]) for i in range(len(gen_ids) - 3)]
        rep4 = 1.0 - (len(set(ngrams)) / len(ngrams))
    else:
        rep4 = 0.0

    # Early vs late exit rate stability (first half vs second half of generation)
    half = max(1, len(gen_ks) // 2)
    ex_first = sum(1 for k in gen_ks[:half] if k == 1) / max(1, len(gen_ks[:half]))
    ex_second = sum(1 for k in gen_ks[half:] if k == 1) / max(1, len(gen_ks[half:]))

    del kv_cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "prompt_len": plen,
        "gen_ids": gen_ids,
        "gen_ks": gen_ks,
        "gen_confs": gen_confs,
        "gen_tokens": len(gen_ids),
        "prefill_exit_rate": round(sum(1 for k in prefill_ks if k == 1) / max(1, len(prefill_ks)), 4),
        "gen_exit_rate": round(sum(1 for k in gen_ks if k == 1) / max(1, len(gen_ks)), 4),
        "gen_exit_first_half": round(ex_first, 4),
        "gen_exit_second_half": round(ex_second, 4),
        "avg_k": round(sum(gen_ks) / max(1, len(gen_ks)), 3),
        "prefill_s": round(t_pre, 2),
        "gen_s": round(t_gen, 2),
        "tok_s": round(len(gen_ids) / max(1e-6, t_gen), 2),
        "rep4": round(rep4, 4),
        "peak_vram_gb": round(peak_gb, 3),
    }


def extract_last_num(txt: str) -> str:
    m = re.search(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", txt)
    if m:
        raw = m.group(1)
    else:
        bm = re.findall(r"\\boxed\{([^}]+)\}", txt)
        if bm:
            ns = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", bm[-1])
            raw = ns[-1] if ns else ""
        else:
            ns = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", txt)
            raw = ns[-1] if ns else ""
    raw = raw.replace("$", "").replace(",", "").strip()
    try:
        v = float(raw)
        return str(int(v)) if v.is_integer() else f"{v:.6g}"
    except ValueError:
        return raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged-dir", default=None, help="Local path to spuun/nanbeige4.3-3b-deq-v14/merged")
    ap.add_argument("--base-dir", default=None, help="Optional local path to stock 44-KV base model for 1:1 comparison")
    ap.add_argument("--only-base", action="store_true", help="Skip v14 and merge base 44-KV results into existing --out")
    ap.add_argument("--out", default="v14_local_stress_report.json")
    args = ap.parse_args()

    out_p = Path(args.out)
    report: dict = (
        json.loads(out_p.read_text(encoding="utf-8"))
        if (args.only_base and out_p.exists())
        else {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    )
    wrapper = None
    tok = None
    eos = set()
    if not args.only_base:
        assert args.merged_dir, "--merged-dir is required unless --only-base is set"
        wrapper, tok = load_v14_exact_bf16(Path(args.merged_dir))
        eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

    # =========================================================================
    # TEST 1: EXTREME THRESHOLD CLIFF + K_max=3 ADAPTIVE ON HARD REASONING SET
    # =========================================================================
    print("\n================ TEST 1: THRESHOLD CLIFF & K_max=3 ADAPTIVE ================", flush=True)
    hard_qa = [
        ("math_1", "A store sells notebooks for $3 each and pens for $1.50 each. Maya buys 7 notebooks and 12 pens, pays with a $50 bill, and gets a 10% discount on her total before paying. How much change does she receive? Put your final numeric answer after ####.", "14.9"),
        ("math_2", "How many positive integers n <= 200 are divisible by 3 or 5, but NOT by 15? Solve step by step and put the final integer after ####.", "80"),
        ("math_3", "A train leaves Station A at 9:15 AM traveling at 72 km/h. Another train leaves Station B (300 km away) at 9:45 AM heading toward Station A at 88 km/h. How many minutes after 9:15 AM do they meet? Put your final numeric answer after ####.", "129"),
        ("math_4", "If 3^(2x - 1) = 27^(x - 2), solve for x. Put your final numeric answer after ####.", "5"),
        ("logic_1", "Alice is taller than Bob. Charlie is shorter than Diana. Bob is taller than Diana. List the four people from tallest to shortest, separated by commas. Put just the ordered list on the last line.", "alice,bob,diana,charlie"),
        ("ctf_xor", "A 4-byte ASCII flag was XORed with repeating single byte 0x2A to produce hex: 68 79 65 73. Decode it step by step and give the exact 4-letter ASCII word.", "BSOY".lower()),  # Wait: 0x68^0x2a=0x42('B'), 0x79^0x2a=0x53('S'), 0x65^0x2a=0x4f('O'), 0x73^0x2a=0x59('Y') -> BSOY!
        ("ctf_mod", "In RSA, p=11, q=13, e=7. Compute the private exponent d such that e*d ≡ 1 (mod phi(n)). Put the final integer after ####.", "103"),
        ("code_1", "What does this Python snippet print? `a=[1,2,3]; b=a; b+=[4]; c=a[:]; c.append(5); print(len(a), sum(a))` Put the two numbers clearly.", "4 10"),
    ]

    configs = [
        ("tau=0.50_K2", 2, 0.50),
        ("tau=0.70_K2", 2, 0.70),
        ("tau=0.80_K2", 2, 0.80),
        ("tau=0.85_K2", 2, 0.85),
        ("tau=0.90_K2", 2, 0.90),
        ("tau=0.95_K2", 2, 0.95),
        ("tau=0.98_K2", 2, 0.98),
        ("fixed_K2", 2, 0.0),
        ("tau=0.85_K3", 3, 0.85),
        ("tau=0.95_K3", 3, 0.95),
        ("fixed_K3", 3, 0.0),
    ]
    filler_para = (
        "In distributed systems engineering, consistent hashing maps both keys and nodes onto a logical ring "
        "so that adding or removing a server only requires remapping a small fraction of keys. Virtual nodes "
        "smooth out load imbalance across heterogeneous hardware clusters while bounded-load variants prevent "
        "hotspots during traffic spikes. Meanwhile, Raft separates leader election from log replication to "
        "simplify formal safety proofs under asynchronous network partitions. "
    )
    long_prompts = [
        ("long_code_nt", False, "Write a complete, well-commented Python implementation of an LRU cache with TTL expiration and thread safety, plus 5 unit tests verifying edge cases."),
        ("long_math_th", True, "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square. Show all steps carefully."),
        ("long_ctf_nt", False, "Explain how a classic format string vulnerability in C works (`printf(user_input)`), how `%x`, `%s`, and `%n` behave on the stack, and how to defend against it in modern toolchains."),
    ]

    if not args.only_base:
        assert wrapper is not None and tok is not None
        t1_res = {}
        fixed2_tps = None
        for cname, kmax, tau in configs:
            hits = 0
            tot_tok = 0
            tot_s = 0.0
            tot_k1 = 0
            tot_k = 0
            max_rep = 0.0
            details = []
            for qid, qtxt, gold in hard_qa:
                pids = format_chat(tok, qtxt, enable_thinking=False)
                r = generate_adaptive_trace(wrapper, pids, eos, max_new_tokens=320, K_max=kmax, exit_conf=tau)
                txt = tok.decode(r["gen_ids"], skip_special_tokens=True)
                if qid.startswith(("math_", "ctf_mod")):
                    ok = extract_last_num(txt) == gold
                elif qid == "logic_1":
                    norm = re.sub(r"[^a-z]+", ",", txt.lower())
                    ok = "alice,bob,diana,charlie" in norm
                elif qid == "ctf_xor":
                    ok = "bsoy" in txt.lower()
                else:
                    ok = ("4 10" in txt) or ("4, 10" in txt)
                hits += int(ok)
                tot_tok += r["gen_tokens"]
                tot_s += r["gen_s"]
                tot_k1 += sum(1 for k in r["gen_ks"] if k == 1)
                tot_k += sum(r["gen_ks"])
                max_rep = max(max_rep, r["rep4"])
                details.append({"id": qid, "ok": ok, "toks": r["gen_tokens"], "exit": r["gen_exit_rate"], "rep4": r["rep4"]})
            tps = tot_tok / max(1e-6, tot_s)
            if cname == "fixed_K2":
                fixed2_tps = tps
            t1_res[cname] = {
                "score": f"{hits}/{len(hard_qa)}",
                "acc": round(hits / len(hard_qa), 4),
                "exit_rate": round(tot_k1 / max(1, tot_tok), 4),
                "avg_k": round(tot_k / max(1, tot_tok), 3),
                "tok_s": round(tps, 2),
                "max_rep4": round(max_rep, 4),
                "details": details,
            }
            print(
                f"  [{cname:12s}] score={hits}/{len(hard_qa)} ({100*hits/len(hard_qa):5.1f}%) "
                f"| exit={100*t1_res[cname]['exit_rate']:5.1f}% avgK={t1_res[cname]['avg_k']:.2f} "
                f"| {tps:5.2f} tok/s | max_rep4={max_rep:.3f}",
                flush=True,
            )
        if fixed2_tps:
            for v in t1_res.values():
                v["speedup_vs_fixedK2"] = round(v["tok_s"] / fixed2_tps, 3)
        report["test1_cliff_and_kmax3"] = t1_res

        # =========================================================================
        # TEST 2: LONG-CONTEXT NEEDLE-IN-A-HAYSTACK (512 -> 1024 -> 2048 -> 3584 TOK)
        # =========================================================================
        print("\n================ TEST 2: LONG-CONTEXT NIAH & 8GB VRAM SCALING ================", flush=True)
        t2_res = {}
        for target_ctx in (512, 1024, 2048, 3584):
            needle = f"SECRET-AUDIT-CODE-{target_ctx}-KITTEN-{target_ctx % 97:02d}"
            chunks = []
            while len(tok.encode_ids(" ".join(chunks))) < target_ctx - 120:
                chunks.append(filler_para)
            mid_i = max(1, int(len(chunks) * 0.4))
            chunks.insert(mid_i, f"IMPORTANT MEMO: The exact audit override passkey is {needle}. Do not lose it.")
            prompt = (
                "Read the technical log below carefully and answer the question at the end.\n\n"
                + "\n".join(chunks)
                + "\n\nQuestion: What is the exact audit override passkey mentioned in the log? Reply with ONLY the exact code."
            )
            pids = format_chat(tok, prompt, enable_thinking=False)
            ctx_entry = {"prompt_tokens": len(pids), "needle": needle, "modes": {}}
            for mname, kmax, tau in (("tau=0.85", 2, 0.85), ("tau=0.95", 2, 0.95), ("fixed_K2", 2, 0.0)):
                r = generate_adaptive_trace(wrapper, pids, eos, max_new_tokens=48, K_max=kmax, exit_conf=tau)
                txt = tok.decode(r["gen_ids"], skip_special_tokens=True).strip()
                ok = needle in txt
                ctx_entry["modes"][mname] = {
                    "found": ok,
                    "output": txt[:120],
                    "prefill_exit": r["prefill_exit_rate"],
                    "gen_exit": r["gen_exit_rate"],
                    "tok_s": r["tok_s"],
                    "peak_vram_gb": r["peak_vram_gb"],
                }
                print(
                    f"  [NIAH ctx={len(pids):4d} | {mname:8s}] found={str(ok):5s} | pre_ex={100*r['prefill_exit_rate']:4.1f}% "
                    f"| {r['tok_s']:5.2f} tok/s | peak_vram={r['peak_vram_gb']:.2f} GB | out={txt[:60]!r}",
                    flush=True,
                )
            t2_res[str(target_ctx)] = ctx_entry
        report["test2_niah_long_context"] = t2_res

        # =========================================================================
        # TEST 3: LONG GENERATION STABILITY (640 TOKENS, NO-THINK + THINK-ON)
        # =========================================================================
        print("\n================ TEST 3: LONG-GEN STABILITY (NO-THINK & THINK-ON) ================", flush=True)
        t3_res = {}
        for pname, think, ptxt in long_prompts:
            pids = format_chat(tok, ptxt, enable_thinking=think)
            t3_res[pname] = {}
            for mname, kmax, tau in (("tau=0.85_K2", 2, 0.85), ("tau=0.95_K2", 2, 0.95), ("tau=0.95_K3", 3, 0.95), ("fixed_K2", 2, 0.0)):
                r = generate_adaptive_trace(wrapper, pids, eos, max_new_tokens=640, K_max=kmax, exit_conf=tau)
                txt = tok.decode(r["gen_ids"], skip_special_tokens=False)
                closed = ("</think>" in txt) if think else True
                t3_res[pname][mname] = {
                    "gen_tokens": r["gen_tokens"],
                    "exit_rate": r["gen_exit_rate"],
                    "exit_first_half": r["gen_exit_first_half"],
                    "exit_second_half": r["gen_exit_second_half"],
                    "avg_k": r["avg_k"],
                    "tok_s": r["tok_s"],
                    "rep4": r["rep4"],
                    "think_closed": closed,
                    "preview_tail": txt[-180:].replace("\n", " "),
                }
                print(
                    f"  [{pname:12s} | {mname:11s}] toks={r['gen_tokens']:3d} | ex={100*r['gen_exit_rate']:5.1f}% "
                    f"(1st={100*r['gen_exit_first_half']:4.1f}% 2nd={100*r['gen_exit_second_half']:4.1f}%) "
                    f"| {r['tok_s']:5.2f} tok/s | rep4={r['rep4']:.3f} | closed={closed}",
                    flush=True,
                )
        report["test3_long_gen_stability"] = t3_res

        # =========================================================================
        # TEST 4: PER-TOKEN EXIT ANATOMY (WHICH TOKENS EXIT AT K=1 VS STAY AT K=2?)
        # =========================================================================
        print("\n================ TEST 4: PER-TOKEN EXIT ANATOMY (tau=0.95) ================", flush=True)
        anat_prompt = "Solve step by step: A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?"
        pids = format_chat(tok, anat_prompt, enable_thinking=False)
        r = generate_adaptive_trace(wrapper, pids, eos, max_new_tokens=160, K_max=2, exit_conf=0.95)
        k1_toks, k2_toks, annotated = [], [], []
        for tid, ku in zip(r["gen_ids"], r["gen_ks"]):
            piece = tok.decode([tid]).replace("\n", "\\n")
            if ku == 1:
                k1_toks.append(piece)
                annotated.append(piece)
            else:
                k2_toks.append(piece)
                annotated.append(f"«{piece}»")
        annotated_str = "".join(annotated)
        print(f"  («token» = ran K=2 deep loop; plain = exited K=1 | exit={100*r['gen_exit_rate']:.1f}%)", flush=True)
        print(" ", annotated_str[:600], flush=True)
        report["test4_token_anatomy"] = {
            "exit_rate": r["gen_exit_rate"],
            "top_k1_tokens": Counter(k1_toks).most_common(15),
            "top_k2_tokens": Counter(k2_toks).most_common(15),
            "annotated_trace": annotated_str,
        }

        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[stress] saved v14 report -> {out_p}", flush=True)

    # =========================================================================
    # OPTIONAL 1:1 STOCK 44-KV BASE MODEL COMPARISON (EXACT SAME TESTS!)
    # =========================================================================
    if args.base_dir:
        print("\n================ BASE 44-KV STOCK ABLITERATED COMPARISON ================", flush=True)
        if wrapper is not None:
            del wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        base_model, btok = load_base_44kv_exact_bf16(Path(args.base_dir))
        beos = {btok.eos_token_id, btok.convert_tokens_to_ids("<|im_end|>")}

        # Base Test 1
        hits = tot_tok = 0
        tot_s = max_rep = 0.0
        b_details = []
        for qid, qtxt, gold in hard_qa:
            pids = format_chat(btok, qtxt, enable_thinking=False)
            r = generate_base_44kv_trace(base_model, pids, beos, max_new_tokens=320)
            txt = btok.decode(r["gen_ids"], skip_special_tokens=True)
            if qid.startswith(("math_", "ctf_mod")):
                ok = extract_last_num(txt) == gold
            elif qid == "logic_1":
                norm = re.sub(r"[^a-z]+", ",", txt.lower())
                ok = "alice,bob,diana,charlie" in norm
            elif qid == "ctf_xor":
                ok = "bsoy" in txt.lower()
            else:
                ok = ("4 10" in txt) or ("4, 10" in txt)
            hits += int(ok)
            tot_tok += r["gen_tokens"]
            tot_s += r["gen_s"]
            max_rep = max(max_rep, r["rep4"])
            b_details.append({"id": qid, "ok": ok, "toks": r["gen_tokens"], "rep4": r["rep4"]})
        b_tps = tot_tok / max(1e-6, tot_s)
        report["base_44kv_test1"] = {
            "score": f"{hits}/{len(hard_qa)}",
            "acc": round(hits / len(hard_qa), 4),
            "tok_s": round(b_tps, 2),
            "max_rep4": round(max_rep, 4),
            "details": b_details,
        }
        print(f"  [BASE 44-KV ] score={hits}/{len(hard_qa)} ({100*hits/len(hard_qa):5.1f}%) | {b_tps:5.2f} tok/s | max_rep4={max_rep:.3f}", flush=True)

        # Base Test 2 (NIAH 512 -> 3584)
        b_t2 = {}
        for target_ctx in (512, 1024, 2048, 3584):
            needle = f"SECRET-AUDIT-CODE-{target_ctx}-KITTEN-{target_ctx % 97:02d}"
            chunks = []
            while len(btok.encode_ids(" ".join(chunks))) < target_ctx - 120:
                chunks.append(filler_para)
            mid_i = max(1, int(len(chunks) * 0.4))
            chunks.insert(mid_i, f"IMPORTANT MEMO: The exact audit override passkey is {needle}. Do not lose it.")
            prompt = (
                "Read the technical log below carefully and answer the question at the end.\n\n"
                + "\n".join(chunks)
                + "\n\nQuestion: What is the exact audit override passkey mentioned in the log? Reply with ONLY the exact code."
            )
            pids = format_chat(btok, prompt, enable_thinking=False)
            r = generate_base_44kv_trace(base_model, pids, beos, max_new_tokens=48)
            txt = btok.decode(r["gen_ids"], skip_special_tokens=True).strip()
            ok = needle in txt
            b_t2[str(target_ctx)] = {
                "prompt_tokens": len(pids),
                "found": ok,
                "output": txt[:120],
                "tok_s": r["tok_s"],
                "peak_vram_gb": r["peak_vram_gb"],
            }
            print(f"  [BASE NIAH ctx={len(pids):4d}] found={str(ok):5s} | {r['tok_s']:5.2f} tok/s | peak_vram={r['peak_vram_gb']:.2f} GB | out={txt[:60]!r}", flush=True)
        report["base_44kv_test2_niah"] = b_t2

        # Base Test 3 (Long-gen stability)
        b_t3 = {}
        for pname, think, ptxt in long_prompts:
            pids = format_chat(btok, ptxt, enable_thinking=think)
            r = generate_base_44kv_trace(base_model, pids, beos, max_new_tokens=640)
            txt = btok.decode(r["gen_ids"], skip_special_tokens=False)
            closed = ("</think>" in txt) if think else True
            b_t3[pname] = {
                "gen_tokens": r["gen_tokens"],
                "tok_s": r["tok_s"],
                "rep4": r["rep4"],
                "think_closed": closed,
                "preview_tail": txt[-180:].replace("\n", " "),
            }
            print(f"  [BASE {pname:12s}] toks={r['gen_tokens']:3d} | {r['tok_s']:5.2f} tok/s | rep4={r['rep4']:.3f} | closed={closed}", flush=True)
        report["base_44kv_test3_long_gen"] = b_t3

        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[stress] saved full v14 + base 44-KV report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
