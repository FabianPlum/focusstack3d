"""End-to-end pipeline: focal stacks -> per-view depth -> per-view clouds ->
pairwise registration -> global pose-graph optimisation -> joint refinement ->
merged cloud. Meshing is intentionally out of scope.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import open3d as o3d

from .cloud import depth_to_cloud, nominal_transform
from .focus import shape_from_focus
from .io_stacks import ViewStack
from .multiview import align_multiview, merge_clouds, nominal_centroid_init


@dataclass
class PipelineConfig:
    focus_method: str = "sml"
    focus_window: int = 5
    z_sign: float = 1.0
    confidence_percentile: float = 60.0
    # voxel size for registration; if None, derived from cloud extent
    reg_voxel: float | None = None
    cloud_downsample: float | None = None  # optional pre-downsample of view clouds
    joint_rounds: int = 12
    lambda_rot: float = 1.0e6  # large => rotations locked to capture angles
    nominal_poses: dict[str, np.ndarray] | None = None  # override per-view init


@dataclass
class PipelineResult:
    view_names: list[str]
    depth_results: list = field(default_factory=list)
    view_clouds: list = field(default_factory=list)
    poses: list = field(default_factory=list)
    merged: o3d.geometry.PointCloud | None = None
    rmse_history: list[float] = field(default_factory=list)
    edges: list = field(default_factory=list)


def _auto_voxel(clouds: list[o3d.geometry.PointCloud]) -> float:
    merged = o3d.geometry.PointCloud()
    for c in clouds:
        merged += c
    aabb = merged.get_axis_aligned_bounding_box()
    diag = np.linalg.norm(aabb.get_extent())
    return float(diag / 100.0)  # ~1% of scene diagonal


def run_pipeline(views: list[ViewStack], cfg: PipelineConfig | None = None) -> PipelineResult:
    cfg = cfg or PipelineConfig()
    result = PipelineResult(view_names=[v.name for v in views])

    # 1) shape from focus -> 2) per-view clouds in their nominal object pose
    clouds: list[o3d.geometry.PointCloud] = []
    nominal_poses: list[np.ndarray] = []
    for v in views:
        dr = shape_from_focus(
            v.stack, z_step=v.z_step, method=cfg.focus_method,
            window=cfg.focus_window, z_sign=cfg.z_sign,
            confidence_percentile=cfg.confidence_percentile,
        )
        result.depth_results.append(dr)

        pcd = depth_to_cloud(dr, px_x=v.px_x, px_y=v.px_y)
        if cfg.cloud_downsample:
            pcd = pcd.voxel_down_sample(cfg.cloud_downsample)
        result.view_clouds.append(pcd)
        clouds.append(pcd)

        if cfg.nominal_poses and v.name in cfg.nominal_poses:
            nominal_poses.append(np.asarray(cfg.nominal_poses[v.name]))
        else:
            nominal_poses.append(nominal_transform(v.name))

    voxel = cfg.reg_voxel or _auto_voxel(clouds)

    # 3-4) seed each view at nominal rotation + centroid-to-origin, then run the
    # annealed multiview pose-graph optimisation (the bundle-adjustment step)
    init_poses = nominal_centroid_init(clouds, nominal_poses)
    mv = align_multiview(
        clouds, init_poses, voxel, rounds=cfg.joint_rounds, lambda_rot=cfg.lambda_rot
    )
    result.edges = mv.edges
    result.poses = mv.poses
    result.rmse_history = mv.rmse_history
    result.merged = mv.merged
    return result


def save_result(result: PipelineResult, out_dir: str, clean: bool = True) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths: dict[str, str] = {}
    if result.merged is not None and len(result.merged.points):
        merged = result.merged
        if clean and len(merged.points) > 100:
            merged, _ = merged.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        p = os.path.join(out_dir, "merged.ply")
        o3d.io.write_point_cloud(p, merged)
        paths["merged"] = p
    for name, cloud, pose in zip(result.view_names, result.view_clouds, result.poses):
        c = o3d.geometry.PointCloud(cloud).transform(np.asarray(pose))
        p = os.path.join(out_dir, f"view_{name}.ply")
        o3d.io.write_point_cloud(p, c)
        paths[name] = p
    return paths
