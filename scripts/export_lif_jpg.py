"""Export every slice of every view + channel from a Leica ``.lif`` as grayscale
JPEGs, for visual inspection of the raw capture. One sub-folder per view;
filenames encode view index, view name, channel, and z-slice.

Within each (view, channel) the stack is contrast-stretched on robust
percentiles (0.5 / 99.9) computed over the *whole* stack, so brightness stays
comparable across z. Autoscaling each slice on its own would flatten the
focus/intensity differences you are trying to inspect.

    uv run python scripts/export_lif_jpg.py datasets/22052026/22052026-01.lif
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image
from readlif.reader import LifFile


def _slug(s: str) -> str:
    s = re.sub(r"[^\w.\-]+", "_", s.strip())
    return re.sub(r"_+", "_", s).strip("_")


def _to_u8(stack: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.9) -> np.ndarray:
    f = stack.astype(np.float32)
    lo, hi = np.percentile(f, [lo_pct, hi_pct])
    if hi <= lo:  # flat / degenerate channel
        lo, hi = float(f.min()), float(f.max())
    if hi <= lo:
        return np.zeros(stack.shape, np.uint8)
    return (np.clip((f - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lif", help="path to a .lif file")
    p.add_argument("--out", default=None,
                   help="output dir (default: <lif dir>/exported_jpg)")
    p.add_argument("--quality", type=int, default=92)
    args = p.parse_args(argv)

    lif = LifFile(args.lif)
    out_root = Path(args.out) if args.out else Path(args.lif).parent / "exported_jpg"
    out_root.mkdir(parents=True, exist_ok=True)

    total = 0
    for vi, im in enumerate(lif.get_iter_image()):
        nz = im.dims.z or 1
        nc = im.channels
        vname = _slug(im.name)
        vdir = out_root / f"{vi:02d}_{vname}"
        vdir.mkdir(parents=True, exist_ok=True)
        for c in range(nc):
            stack = np.stack(
                [np.asarray(im.get_frame(z=z, t=0, c=c)) for z in range(nz)], axis=0
            )
            u8 = _to_u8(stack)
            for z in range(nz):
                fn = vdir / f"{vi:02d}_{vname}_ch{c}_z{z:03d}.jpg"
                Image.fromarray(u8[z], mode="L").save(fn, quality=args.quality)
                total += 1
        print(f"  [{vi}] {im.name!r}: {nz} z x {nc} ch -> {vdir.name}/")
    print(f"wrote {total} JPEGs under {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
