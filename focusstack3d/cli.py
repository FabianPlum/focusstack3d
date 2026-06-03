"""Command-line interface.

Examples
--------
Directory of per-view TIFF stacks (one sub-directory per view)::

    python -m focusstack3d run \\
        --input /data/beetle_views --output /data/beetle_recon \\
        --px 0.45 --z-step 2.0 --units um

Leica .lif file (voxel size read from metadata)::

    python -m focusstack3d run --lif /data/beetle.lif --output /data/beetle_recon

Generate a synthetic validation dataset::

    python -m focusstack3d synth --output /tmp/synth
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .io_stacks import load_dataset_dir, load_lif
from .pipeline import PipelineConfig, run_pipeline, save_result


def _run(args: argparse.Namespace) -> int:
    if args.lif:
        views = load_lif(args.lif)
    elif args.input:
        views = load_dataset_dir(args.input, px_x=args.px, px_y=args.py or args.px,
                                 z_step=args.z_step)
    else:
        print("error: provide --input <dir> or --lif <file>", file=sys.stderr)
        return 2

    print(f"loaded {len(views)} views: {', '.join(v.name for v in views)}")
    cfg = PipelineConfig(
        focus_method=args.focus_method,
        focus_window=args.focus_window,
        z_sign=args.z_sign,
        confidence_percentile=args.confidence_percentile,
        joint_rounds=args.rounds,
        lambda_rot=args.lambda_rot,
        reg_voxel=args.voxel,
    )
    result = run_pipeline(views, cfg)
    paths = save_result(result, args.output)

    print("per-pair overlap at final poses:")
    for i, j, f in result.edges:
        print(f"  {result.view_names[i]:>10s} <-> {result.view_names[j]:<10s} {f:.2f}")
    print("joint-solve residual history:",
          [round(x, 4) for x in result.rmse_history])
    if result.merged is not None:
        print(f"merged cloud: {len(result.merged.points)} points -> {paths.get('merged')}")
    return 0


def _synth(args: argparse.Namespace) -> int:
    from . import synthetic
    synthetic.generate(args.output, res=args.res, n_slices=args.slices, seed=args.seed)
    print(f"wrote synthetic dataset to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="focusstack3d")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="reconstruct from focal stacks")
    src = r.add_argument_group("input")
    src.add_argument("--input", help="dataset directory (one sub-dir per view)")
    src.add_argument("--lif", help="Leica .lif file (one image per view)")
    r.add_argument("--output", required=True, help="output directory for .ply files")
    r.add_argument("--px", type=float, default=1.0, help="lateral pixel size")
    r.add_argument("--py", type=float, default=None, help="lateral pixel size (y); defaults to --px")
    r.add_argument("--z-step", dest="z_step", type=float, default=1.0, help="axial slice spacing")
    r.add_argument("--units", default="px", help="label only (e.g. um)")
    r.add_argument("--focus-method", default="sml", choices=["sml", "tenengrad", "brenner", "variance"])
    r.add_argument("--focus-window", type=int, default=5)
    r.add_argument("--z-sign", dest="z_sign", type=float, default=1.0, help="+1 or -1 focus direction")
    r.add_argument("--confidence-percentile", type=float, default=60.0)
    r.add_argument("--rounds", type=int, default=12, help="joint-solve annealing rounds")
    r.add_argument("--lambda-rot", dest="lambda_rot", type=float, default=1.0e6,
                   help="rotation regularisation (large=lock rotations to capture angles)")
    r.add_argument("--voxel", type=float, default=None, help="registration voxel (default ~1%% of scene)")
    r.set_defaults(func=_run)

    s = sub.add_parser("synth", help="generate a synthetic validation dataset")
    s.add_argument("--output", required=True)
    s.add_argument("--res", type=int, default=256)
    s.add_argument("--slices", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=_synth)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
