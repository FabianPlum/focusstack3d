"""End-to-end validation of the pipeline on synthetic data.

Builds a synthetic 6-view focal-stack dataset, runs the full reconstruction
pipeline, scores per-view depth and the merged cloud against ground truth, and
writes two figures (recovered depth maps, and the merged cloud in three
projections). Also doubles as a regression gate: it exits non-zero if the
merged-vs-ground-truth chamfer error exceeds ``--max-chamfer``.

Run it through uv so it uses the project environment::

    uv run python scripts/validate.py
    uv run python scripts/validate.py --out validation_out --max-chamfer 8
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d

from focusstack3d import (
    PipelineConfig,
    load_dataset_dir,
    run_pipeline,
    save_result,
    synthetic,
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Validate focusstack3d on synthetic data.")
    p.add_argument(
        "--out",
        type=Path,
        default=repo_root / "validation_out",
        help="output directory for figures and the reconstruction (default: ./validation_out)",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=None,
        help="where to write the synthetic dataset (default: a temp dir)",
    )
    p.add_argument("--res", type=int, default=220, help="render resolution per view")
    p.add_argument("--slices", type=int, default=40, help="focal-stack depth per view")
    p.add_argument("--seed", type=int, default=3, help="specimen/texture seed")
    p.add_argument("--rounds", type=int, default=4, help="joint-solve annealing rounds")
    p.add_argument(
        "--max-chamfer",
        type=float,
        default=8.0,
        help="regression gate: fail if chamfer RMSE %% of diagonal exceeds this",
    )
    p.add_argument(
        "--no-figures", action="store_true", help="skip writing matplotlib figures"
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    data_ctx = (
        tempfile.TemporaryDirectory()
        if args.data is None
        else None
    )
    data_dir = Path(data_ctx.name) / "synthetic" if data_ctx else args.data
    data_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("1) generating synthetic 6-view focal-stack dataset")
    gt = synthetic.generate(str(data_dir), res=args.res, n_slices=args.slices, seed=args.seed)
    print(f"   wrote {len(gt['views'])} views x {args.slices} slices to {data_dir}")

    print("=" * 64)
    print("2) loading + running pipeline")
    views = load_dataset_dir(str(data_dir))
    # fixed objective: one lateral pixel size and one axial step for all views
    for v in views:
        v.px_x = v.px_y = gt["px"]
        v.z_step = gt["z_step"]

    cfg = PipelineConfig(focus_method="sml", joint_rounds=args.rounds, confidence_percentile=55.0)
    result = run_pipeline(views, cfg)

    # ---- per-view depth accuracy (shape from focus) --------------------------
    print("=" * 64)
    print("3) per-view shape-from-focus accuracy (slice units)")
    depth_rmse = {}
    for name, dr in zip(result.view_names, result.depth_results):
        gt_slice = gt["gt_slices"][name]
        m = dr.mask & (gt_slice > 0)
        err = dr.depth_index[m] - gt_slice[m]
        rmse = float(np.sqrt(np.mean(err**2)))
        depth_rmse[name] = rmse
        print(f"   {name:10s}  depth RMSE = {rmse:5.2f} slices   foreground px = {m.sum()}")
    print(f"   mean depth RMSE = {np.mean(list(depth_rmse.values())):.2f} slices")

    # ---- registration edges --------------------------------------------------
    print("=" * 64)
    print("4) pairwise overlap at final poses (i, j, fitness)")
    for i, j, f in result.edges:
        print(f"   {result.view_names[i]:10s} <-> {result.view_names[j]:10s}  fitness={f:.2f}")
    print("   joint-solve residual history:", [round(x, 4) for x in result.rmse_history])

    # ---- merged vs ground truth, up to a global rigid transform --------------
    print("=" * 64)
    print("5) merged cloud vs ground truth")
    merged = result.merged
    gt_pcd = gt["gt_pcd"]
    merged_d = merged.voxel_down_sample(0.01)
    gt_d = gt_pcd.voxel_down_sample(0.01)
    merged_d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    gt_d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    T0 = np.eye(4)
    T0[:3, 3] = gt_d.get_center() - merged_d.get_center()
    icp = o3d.pipelines.registration.registration_icp(
        merged_d, gt_d, 0.2, T0,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200),
    )
    merged_aligned = o3d.geometry.PointCloud(merged).transform(icp.transformation)
    d_m2g = np.asarray(merged_aligned.compute_point_cloud_distance(gt_pcd))
    d_g2m = np.asarray(gt_pcd.compute_point_cloud_distance(merged_aligned))
    diag = np.linalg.norm(gt_pcd.get_axis_aligned_bounding_box().get_extent())
    chamfer_pct = 100 * np.sqrt(((d_m2g**2).mean() + (d_g2m**2).mean()) / 2) / diag
    print(f"   object bbox diagonal           = {diag:.3f}")
    print(f"   merged->GT  mean / RMSE        = {d_m2g.mean():.4f} / {np.sqrt((d_m2g**2).mean()):.4f}")
    print(f"   GT->merged  mean (completeness)= {d_g2m.mean():.4f}")
    print(f"   chamfer RMSE as % of diagonal  = {chamfer_pct:.2f}%")
    print(f"   final registration fitness     = {icp.fitness:.3f}")

    paths = save_result(result, str(args.out))
    print("   saved:", list(paths.keys()))

    if not args.no_figures:
        _write_figures(result, gt, args.out)

    print("=" * 64)
    if chamfer_pct > args.max_chamfer:
        print(f"FAIL: chamfer {chamfer_pct:.2f}% exceeds gate {args.max_chamfer:.2f}%")
        return 1
    print(f"PASS: chamfer {chamfer_pct:.2f}% within gate {args.max_chamfer:.2f}%")
    return 0


def _write_figures(result, gt, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("=" * 64)
    print("6) figures")
    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    for c, (name, dr) in enumerate(zip(result.view_names, result.depth_results)):
        axes[0, c].imshow(dr.aif if dr.aif.ndim == 2 else dr.aif[..., 0], cmap="gray")
        axes[0, c].set_title(name)
        axes[0, c].axis("off")
        dd = np.where(dr.mask, dr.depth_index, np.nan)
        axes[1, c].imshow(dd, cmap="viridis")
        axes[1, c].axis("off")
        gg = np.where(gt["gt_slices"][name] > 0, gt["gt_slices"][name], np.nan)
        axes[2, c].imshow(gg, cmap="viridis")
        axes[2, c].axis("off")
    for r, lab in enumerate(["all-in-focus", "recovered depth", "ground-truth depth"]):
        axes[r, 0].text(-0.3, 0.5, lab, transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="center", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_dir / "depth_maps.png", dpi=110, bbox_inches="tight")

    def proj(ax, pts, cols, a, b, title):
        ax.scatter(pts[:, a], pts[:, b], c=cols, s=0.4, linewidths=0)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.axis("off")

    palette = plt.cm.tab10(np.linspace(0, 1, len(result.view_names)))
    allpts, allcol = [], []
    for k, (cloud, pose) in enumerate(zip(result.view_clouds, result.poses)):
        c = o3d.geometry.PointCloud(cloud).transform(np.asarray(pose))
        p = np.asarray(c.points)
        allpts.append(p)
        allcol.append(np.tile(palette[k, :3], (len(p), 1)))
    allpts = np.vstack(allpts)
    allcol = np.vstack(allcol)
    fig2, ax2 = plt.subplots(1, 3, figsize=(15, 5))
    proj(ax2[0], allpts, allcol, 0, 1, "XY  (coloured by source view)")
    proj(ax2[1], allpts, allcol, 0, 2, "XZ")
    proj(ax2[2], allpts, allcol, 1, 2, "YZ")
    plt.tight_layout()
    fig2.savefig(out_dir / "merged_cloud.png", dpi=110, bbox_inches="tight")
    print(f"   wrote {out_dir / 'depth_maps.png'}, {out_dir / 'merged_cloud.png'}")


if __name__ == "__main__":
    raise SystemExit(main())
