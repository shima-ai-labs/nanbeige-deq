"""Export a merged Nanbeige-DEQ checkpoint (config + safetensors + deq_config.json + deq_extras.pt)
to GGUF via a patched llama.cpp checkout, and optionally quantize it (e.g. Q4_K_M / Q8_0).

Usage:
    python scripts/export_gguf_deq.py \
        --model-dir local_models/v14_merged \
        --llama-cpp-dir /path/to/llama.cpp \
        --out-f16 local_models/v14-f16.gguf \
        --quant Q4_K_M
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Nanbeige-DEQ to GGUF (+ optional quantization).")
    ap.add_argument("--model-dir", required=True, help="Merged HF dir containing deq_config.json & deq_extras.pt")
    ap.add_argument("--llama-cpp-dir", required=True, help="Path to patched llama.cpp repo")
    ap.add_argument("--out-f16", required=True, help="Output F16/BF16 GGUF path")
    ap.add_argument("--outtype", default="f16", choices=["f16", "bf16", "f32"], help="Base GGUF dtype")
    ap.add_argument("--quant", default="", help="Optional llama-quantize type (e.g. Q4_K_M, Q5_K_M, Q8_0)")
    ap.add_argument("--out-quant", default="", help="Optional quantized GGUF path (defaults to <stem>-<quant>.gguf)")
    ap.add_argument("--quantize-bin", default="", help="Path to llama-quantize binary (auto-detected under <llama-cpp-dir>/build/bin)")
    args = ap.parse_args()

    model_dir = Path(args.model_dir).resolve()
    llama_dir = Path(args.llama_cpp_dir).resolve()
    out_f16 = Path(args.out_f16).resolve()
    out_f16.parent.mkdir(parents=True, exist_ok=True)

    for req in ("config.json", "deq_config.json", "deq_extras.pt"):
        if not (model_dir / req).exists():
            raise FileNotFoundError(f"Missing {req} in {model_dir}")

    conv_nb = llama_dir / "conversion" / "nanbeige.py"
    if not conv_nb.exists() or "_has_deq_extras" not in conv_nb.read_text(encoding="utf-8"):
        raise RuntimeError(
            f"{llama_dir} does not look patched with patches/llama_cpp_nanbeige_deq.patch "
            f"(missing _has_deq_extras in conversion/nanbeige.py)"
        )

    env = os.environ.copy()
    py_paths = [str(llama_dir / "gguf-py"), str(llama_dir)]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    cmd = [
        sys.executable,
        str(llama_dir / "convert_hf_to_gguf.py"),
        str(model_dir),
        "--outfile",
        str(out_f16),
        "--outtype",
        args.outtype,
    ]
    print("[export-gguf] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)
    print(f"[export-gguf] wrote {out_f16} ({out_f16.stat().st_size / (1024**3):.2f} GiB)", flush=True)

    if args.quant:
        qbin = Path(args.quantize_bin) if args.quantize_bin else (llama_dir / "build" / "bin" / "llama-quantize")
        if not qbin.exists() and (qbin.with_suffix(".exe")).exists():
            qbin = qbin.with_suffix(".exe")
        if not qbin.exists():
            raise FileNotFoundError(f"llama-quantize binary not found at {qbin}")
        out_q = Path(args.out_quant).resolve() if args.out_quant else out_f16.with_name(
            f"{out_f16.stem.removesuffix('-f16').removesuffix('-bf16').removesuffix('-f32')}-{args.quant.lower()}.gguf"
        )
        qcmd = [str(qbin), str(out_f16), str(out_q), args.quant]
        print("[export-gguf] quantizing:", " ".join(qcmd), flush=True)
        subprocess.run(qcmd, check=True)
        print(f"[export-gguf] wrote {out_q} ({out_q.stat().st_size / (1024**3):.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
