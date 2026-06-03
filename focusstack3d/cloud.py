"""Build a per-view point cloud from a shape-from-focus depth map and place it
into a common object frame using the (approximate) known capture orientation.

The microscope is treated as an orthographic camera: a pixel (u, v) with
recovered depth d maps to the local camera point

    X_cam = (u * px_x,  v * px_y,  d)

where ``px_x`` / ``px_y`` are the lateral pixel sizes and d is already metric.
For the low-overlap 6-view problem the single most useful prior is that we
roughly know how the sample was rotated for each view (the cube faces). Seeding
registration with those nominal rotations turns a near-hopeless global search
into a local refinement, so they are baked in here as defaults and can be
overridden per dataset.
"""

from __future__ import annotations

import numpy as np
import open3d as o3d

from .focus import DepthResult


# Nominal sample orientations for a 6-view "tomographic" capture. Each entry is
# the rotation that brings a view's local camera frame into the shared object
# frame, assuming the optical axis is +Z (into the sample) and the animal was
# rotated to present each face. These are deliberately coarse; ICP refines them.
def _rot(axis: str, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


NOMINAL_ORIENTATIONS: dict[str, np.ndarray] = {
    "dorsal": np.eye(3),
    "ventral": _rot("x", 180.0),
    "anterior": _rot("x", 90.0),
    "posterior": _rot("x", -90.0),
    "left": _rot("y", 90.0),
    "right": _rot("y", -90.0),
}


def nominal_transform(view_name: str) -> np.ndarray:
    """4x4 init pose for a named view, or identity if the name is unknown."""
    T = np.eye(4)
    for key, R in NOMINAL_ORIENTATIONS.items():
        if key in view_name.lower():
            T[:3, :3] = R
            return T
    return T


def depth_to_cloud(
    depth: DepthResult,
    px_x: float = 1.0,
    px_y: float = 1.0,
    use_color: bool = True,
    estimate_normals: bool = True,
    normal_radius: float | None = None,
) -> o3d.geometry.PointCloud:
    """Back-project a :class:`DepthResult` into an Open3D point cloud (local
    camera frame, before the view orientation is applied)."""
    h, w = depth.depth_metric.shape
    vs, us = np.nonzero(depth.mask)
    if vs.size == 0:
        return o3d.geometry.PointCloud()

    z = depth.depth_metric[vs, us]
    pts = np.stack([us * px_x, vs * px_y, z], axis=1).astype(np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    if use_color and depth.aif.ndim == 3:
        cols = depth.aif[vs, us].astype(np.float64)
        if cols.max() > 1.0:
            cols = cols / 255.0
        pcd.colors = o3d.utility.Vector3dVector(cols[:, :3])
    elif use_color:
        g = depth.aif[vs, us].astype(np.float64)
        g = g / (g.max() + 1e-9)
        pcd.colors = o3d.utility.Vector3dVector(np.stack([g, g, g], axis=1))

    if estimate_normals:
        if normal_radius is None:
            normal_radius = 3.0 * max(px_x, px_y)
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30)
        )
        pcd.orient_normals_towards_camera_location(np.array([0.0, 0.0, -1e6]))
    return pcd


def preprocess(
    pcd: o3d.geometry.PointCloud,
    voxel: float,
    estimate_normals: bool = True,
) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    """Voxel-downsample, (re)estimate normals and compute FPFH features for
    feature-based global registration."""
    down = pcd.voxel_down_sample(voxel)
    if estimate_normals or not down.has_normals():
        down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=2.0 * voxel, max_nn=30)
        )
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        down, o3d.geometry.KDTreeSearchParamHybrid(radius=5.0 * voxel, max_nn=100)
    )
    return down, fpfh
