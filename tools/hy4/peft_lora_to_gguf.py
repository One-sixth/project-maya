#!/usr/bin/env python3
"""Convert a PEFT BF16 LoRA safetensors adapter into Hy4's rank 1..64 F32 LoRA GGUF.

Target: GCSA-AiLab/Hy4.1-Flash-Uncensored-LoRA (r=64, alpha=64, layers 8..39,
self_attn.o_proj / mlp.routed_expert_up_proj / mlp.shared_experts.down_proj).

GGUF dims put ne[0] first. PEFT lora_A is [R, K] and lora_B is [E, R], so we store
  lora_a = lora_A.T  as [K, R]   (a[k, j] = A[j, k])
  lora_b = lora_B.T  as [R, E]   (b[j, e] = B[e, j])
BF16 -> F32 is an exact widening; no requantization.
"""

import argparse
import hashlib
import json
import pathlib
import re
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from gguf_writer import GGUFWriter  # noqa: E402

EXPECTED_SHA256 = "9353567fe624a444736af3b16f07c4ddbbd5d094f3491020b3b2dd2d01895a02"
MODULE_TO_WRITER = {
    "self_attn.o_proj": "attn_output",
    "mlp.routed_expert_up_proj": "ffn_routed_up",
    "mlp.shared_experts.down_proj": "ffn_down_shexp",
}
NAME_RE = re.compile(r".*\.layers\.(\d+)\.(.+?)\.lora_([AB])(?:\.[A-Za-z0-9_]+)?\.weight$")


def bf16_to_f32(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    return (u << 16).view(np.float32)


def read_safetensors(path: pathlib.Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype = info["dtype"]
            s, e = info["data_offsets"]
            f.seek(base + s)
            raw = f.read(e - s)
            if dtype == "BF16":
                arr = bf16_to_f32(raw)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype="<f4").copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            else:
                raise ValueError(f"unsupported dtype {dtype} for {name}")
            out[name] = arr.reshape(info["shape"])
        return out


def load_pack_geom(path: pathlib.Path | None) -> dict[tuple[int, str], int]:
    """Return {(layer, writer): K} from a pack's tensors.txt (ne0 first)."""
    if path is None or not path.exists():
        return {}
    geom = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 8 or parts[0] != "t":
            continue
        name = parts[1]
        m = re.match(r"blk\.(\d+)\.(attn_output|ffn_routed_up|ffn_down_shexp)\.weight$", name)
        if m:
            geom[(int(m.group(1)), m.group(2))] = int(parts[6])
    return geom


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--pack-tensors", type=pathlib.Path, default=None,
                    help="optional pack tensors.txt to cross-check per-layer K")
    ap.add_argument("--expected-sha256", default=EXPECTED_SHA256)
    ap.add_argument("--name", default="Hy4.1-Flash Uncensored LoRA r64")
    args = ap.parse_args()

    src = args.adapter_dir / "adapter_model.safetensors"
    cfg = json.loads((args.adapter_dir / "adapter_config.json").read_text())
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if args.expected_sha256 and digest != args.expected_sha256:
        raise SystemExit(f"SHA-256 mismatch: {digest} != {args.expected_sha256}")
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if not (1 <= r <= 64):
        raise SystemExit(f"unsupported rank {r} (expected 1..64)")
    targets = cfg["target_modules"]
    if set(targets) != {"o_proj", "routed_expert_up_proj", "down_proj"}:
        raise SystemExit(f"unexpected target_modules {targets}")
    tensors = read_safetensors(src)
    geom = load_pack_geom(args.pack_tensors)

    pairs: dict[tuple[int, str], dict] = {}
    for name, arr in tensors.items():
        m = NAME_RE.match(name)
        if not m:
            continue
        layer = int(m.group(1))
        module = m.group(2)
        side = m.group(3)
        writer = MODULE_TO_WRITER.get(module)
        if writer is None:
            raise SystemExit(f"unexpected target module {module} in {name}")
        k = pairs.setdefault((layer, writer), {})
        key = "A" if side == "A" else "B"
        if key in k:
            raise SystemExit(f"duplicate {key} for layer {layer} writer {writer}")
        k[key] = arr

    if not pairs:
        raise SystemExit("no PEFT LoRA tensors found")
    w = GGUFWriter()
    writers_seen = set()
    for (layer, writer), ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            raise SystemExit(f"unpaired A/B at layer {layer} writer {writer}")
        A, B = ab["A"], ab["B"]
        if A.ndim != 2 or B.ndim != 2:
            raise SystemExit(f"non-2D LoRA tensor at layer {layer} writer {writer}")
        if A.shape[0] != r or B.shape[1] != r or B.shape[0] != 3072:
            raise SystemExit(f"rank/shape mismatch at layer {layer} writer {writer}: {A.shape} {B.shape}")
        E = B.shape[0]
        if E != 3072:
            raise SystemExit(f"unexpected output dim {E} at layer {layer} writer {writer}")
        K = A.shape[1]
        if (layer, writer) in geom and geom[(layer, writer)] != K:
            raise SystemExit(f"pack K mismatch at layer {layer} writer {writer}: {K} != {geom[(layer, writer)]}")
        a = np.ascontiguousarray(A.T, dtype="<f4")   # [K, R]
        b = np.ascontiguousarray(B.T, dtype="<f4")   # [R, E]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise SystemExit(f"non-finite value at layer {layer} writer {writer}")
        w.add_f32(f"blk.{layer}.{writer}.weight.lora_a", a)
        w.add_f32(f"blk.{layer}.{writer}.weight.lora_b", b)
        writers_seen.add(writer)

    target_str = ",".join(sorted(writers_seen))
    w.add("general.architecture", "hy_v4_flash", "string")
    w.add("general.type", "adapter", "string")
    w.add("general.name", args.name, "string")
    w.add("adapter.type", "lora", "string")
    w.add("adapter.lora.alpha", alpha, "f32")
    w.add("adapter.lora.rank", r, "u32")
    w.add("adapter.lora.target", target_str, "string")
    w.add("adapter.source_sha256", digest, "string")
    w.add("adapter.source_repo", cfg.get("base_model_name_or_path", ""), "string")
    w.add("adapter.lora.scale_note", "alpha/rank = 1; --lora-scale is the strength knob", "string")
    out = w.write(args.out)
    print(f"wrote {out}: {len(pairs)} pairs, rank {r}, alpha {alpha:g}, targets {target_str}, sha256 {digest}")


if __name__ == "__main__":
    raise SystemExit(main())
