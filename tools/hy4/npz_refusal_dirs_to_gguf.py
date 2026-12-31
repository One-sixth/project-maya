#!/usr/bin/env python3
"""Convert hy41_refusal_dirs.npz into Hy4's per-layer abliteration GGUF.

Source: Provider/Hy4.1-flash-Uncensored-GGUF/hy41_refusal_dirs.npz
  r_biproj [42,3072] f32, r_raw, mu_harm, mu_safe [42,3072] f32, snr [42] f32.

Reproduces the author's SNR-gated surgical window and edge taper (ABLITERATION.md §4):
  peak = layer_min + argmax(snr[layer_min:layer_max+1])
  rel  = snr[l] / snr[peak]
  rel >= snr_gate : alpha_l = min(1, (l - layer_min + 1)/3, (layer_max - l + 1)/3)
  rel <  snr_gate : alpha_l = rel / snr_gate
  outside window  : alpha_l = 0

The GGUF stores one unit direction per layer (`direction.N`, 1-based) plus the taper (multiplied by strength in the engine)
per-layer alpha schedule. Column-norm preservation is a separate engine stage (input-channel c_j scaling);
the converter defaults the flag to 0; pass --norm-preserve 1 once the engine stage is enabled.
"""

import argparse
import hashlib
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from gguf_writer import GGUFWriter  # noqa: E402

EXPECTED_SHA256 = "1afaff62eed34be3cc3871f37af802321ffa3f58429acf07ab3f2b6243df4baf"


def taper_alpha(snr: np.ndarray, layer_min: int, layer_max: int, gate: float) -> tuple[np.ndarray, int]:
    n = snr.shape[0]
    peak = int(layer_min + np.argmax(snr[layer_min:layer_max + 1]))
    peak_snr = float(snr[peak])
    alpha = np.zeros(n, dtype=np.float32)
    for l in range(layer_min, layer_max + 1):
        rel = max(0.0, float(snr[l]) / max(peak_snr, 1e-6))
        if rel >= gate:
            alpha[l] = min(1.0, (l - layer_min + 1) / 3.0, (layer_max - l + 1) / 3.0)
        else:
            alpha[l] = rel / max(gate, 1e-6)
    return alpha, peak


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--layer-min", type=int, default=16)
    ap.add_argument("--layer-max", type=int, default=39)
    ap.add_argument("--snr-gate", type=float, default=0.35)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--norm-preserve", type=int, default=0, choices=[0, 1],
                    help="1 only when the engine has input-channel column-norm preservation wired")
    ap.add_argument("--expected-sha256", default=EXPECTED_SHA256)
    args = ap.parse_args()

    digest = hashlib.sha256(args.npz.read_bytes()).hexdigest()
    if args.expected_sha256 and digest != args.expected_sha256:
        raise SystemExit(f"SHA-256 mismatch: {digest} != {args.expected_sha256}")
    with np.load(args.npz, allow_pickle=False) as d:
        r = np.asarray(d["r_biproj"], dtype=np.float32)
        snr = np.asarray(d["snr"], dtype=np.float32)
    n, dim = r.shape
    if dim != 3072 or snr.shape != (n,) or n != 42:
        raise SystemExit(f"unexpected shapes: r_biproj={r.shape}, snr={snr.shape}")
    if not (np.isfinite(r).all() and np.isfinite(snr).all()):
        raise SystemExit("non-finite values in npz")
    if not (0 <= args.layer_min <= args.layer_max < n):
        raise SystemExit("invalid layer window")
    if args.strength <= 0 or not np.isfinite(args.strength):
        raise SystemExit("strength must be finite and > 0")
    alpha, peak = taper_alpha(snr, args.layer_min, args.layer_max, args.snr_gate)

    w = GGUFWriter()
    w.add("general.architecture", "controlvector", "string")
    w.add("general.name", "Hy4.1-flash per-layer biprojected refusal directions", "string")
    w.add("controlvector.layer_count", 0, "u32")
    w.add("hy4.ablate.per_layer", 1, "u32")
    w.add("hy4.ablate.version", 1, "u32")
    w.add("hy4.ablate.n_layer", n, "u32")
    w.add("hy4.ablate.hidden", dim, "u32")
    w.add("hy4.ablate.pre_norm", 1, "u32")
    w.add("hy4.ablate.norm_preserve", args.norm_preserve, "u32")
    w.add("hy4.ablate.layer_min", args.layer_min, "u32")
    w.add("hy4.ablate.layer_max", args.layer_max, "u32")
    w.add("hy4.ablate.snr_gate", args.snr_gate, "f32")
    w.add("hy4.ablate.strength", args.strength, "f32")
    w.add("hy4.ablate.peak_layer", peak, "u32")
    w.add("hy4.ablate.source_sha256", digest, "string")
    w.add("hy4.ablate.c_source", "dequantized pack weights at engine load", "string")
    w.add("hy4.ablate.scale_note", "--ablate-scale overrides strength; alpha is taper (multiplied by strength in the engine)", "string")
    for l in range(n):
        rv = r[l]
        rn = np.linalg.norm(rv.astype(np.float64)) + 1e-8
        w.add_f32(f"direction.{l + 1}", (rv / rn).astype(np.float32))
    w.add_f32("hy4.ablate.alpha", alpha)
    w.add_f32("hy4.ablate.snr", snr)
    out = w.write(args.out)
    active = int(np.count_nonzero(alpha > 0))
    print(f"wrote {out}: {n} directions [{dim}], active layers {active}, peak L{peak}, sha256 {digest}")


if __name__ == "__main__":
    raise SystemExit(main())
