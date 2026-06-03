"""Print the structure of a Leica ``.lif`` file: one row per image (= one view),
with its dimensions and embedded voxel scale. Handy for sanity-checking a
capture before running the reconstruction.

    uv run python scripts/inspect_lif.py datasets/22052026/22052026-01.lif
"""

from __future__ import annotations

import argparse

from readlif.reader import LifFile


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lif", help="path to a .lif file")
    args = p.parse_args(argv)

    lif = LifFile(args.lif)
    imgs = list(lif.get_iter_image())
    print(f"{args.lif}: {len(imgs)} image(s) / view(s)")
    for i, im in enumerate(imgs):
        d = im.dims
        scale = getattr(im, "scale", None)
        # readlif scale is px per physical unit; report size per px where available
        if scale:
            px = [f"{1.0 / s:.4g}" if s else "?" for s in scale[:3]]
            phys = f"px/step (x,y,z) = ({px[0]}, {px[1]}, {px[2]})"
        else:
            phys = "no scale metadata"
        print(
            f"  [{i}] {im.name!r:32s} "
            f"x={d.x} y={d.y} z={d.z} t={d.t} ch={im.channels}  {phys}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
