"""Synthetic 6-view focal-stack generator for validating the pipeline end to end.

A procedural "specimen" (a lumpy blob built from several ellipsoidal Gaussians)
stands in for an arthropod. For each of the six nominal views the mesh is
rotated into that view's camera frame, an orthographic depth map is ray-cast,
and a focal stack is synthesised by applying depth-dependent blur to a textured
all-in-focus image. The result mimics the real input: per-view stacks with an
unknown axial offset and only partial mutual overlap.
"""

from __future__ import annotations

import os

import numpy as np
import open3d as o3d
import tifffile

from .cloud import NOMINAL_ORIENTATIONS


def make_specimen(seed: int = 0, n_points: int = 120_000) -> o3d.geometry.TriangleMesh:
    rng = np.random.default_rng(seed)
    # body + head + a few bumps, as a union of scaled spheres -> watertight-ish mesh
    mesh = o3d.geometry.TriangleMesh()
    blobs = [
        ((0, 0, 0), (1.0, 0.55, 0.45)),
        ((1.05, 0, 0.1), (0.45, 0.4, 0.4)),     # head, +x
        ((-0.9, 0, 0.05), (0.5, 0.45, 0.4)),    # abdomen, -x
        ((0.2, 0.0, 0.35), (0.35, 0.3, 0.3)),   # dorsal bump (+z only)
        ((0.0, 0.42, 0.05), (0.28, 0.22, 0.22)),  # left-only nub (+y)
        ((-0.45, -0.3, -0.2), (0.22, 0.3, 0.25)),  # ventral-right nub
    ]
    for center, scale in blobs:
        s = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=30)
        s.scale(1.0, center=(0, 0, 0))
        v = np.asarray(s.vertices) * np.array(scale) + np.array(center)
        s.vertices = o3d.utility.Vector3dVector(v)
        mesh += s
    mesh.remove_duplicated_vertices()
    mesh.compute_vertex_normals()
    return mesh


def _orthographic_depth(
    mesh: o3d.geometry.TriangleMesh,
    R_obj_from_cam: np.ndarray,
    res: int = 256,
    fov: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Ray-cast an orthographic depth map looking along +Z of the camera frame.

    If ``fov`` (lateral field of view in world units) is given it is used for
    every view so the lateral pixel size is identical across views, matching a
    real microscope with a fixed objective. Returns (depth, mask, px, fov_used).
    """
    Rt = R_obj_from_cam.T
    m = o3d.geometry.TriangleMesh(mesh)
    m.vertices = o3d.utility.Vector3dVector((Rt @ np.asarray(mesh.vertices).T).T)

    aabb = m.get_axis_aligned_bounding_box()
    ext = aabb.get_extent()
    cx, cy, _ = aabb.get_center()
    if fov is None:
        fov = max(ext[0], ext[1]) * 1.15
    half = 0.5 * fov
    px = fov / res

    xs = np.linspace(cx - half, cx + half, res)
    ys = np.linspace(cy - half, cy + half, res)
    gx, gy = np.meshgrid(xs, ys)
    z0 = aabb.get_min_bound()[2] - 1.0
    origins = np.stack([gx, gy, np.full_like(gx, z0)], axis=-1).reshape(-1, 3)
    dirs = np.tile(np.array([0, 0, 1.0], np.float32), (origins.shape[0], 1))
    rays = np.concatenate([origins, dirs], axis=1).astype(np.float32)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    t_hit = ans["t_hit"].numpy().reshape(res, res)
    mask = np.isfinite(t_hit)
    depth = np.where(mask, z0 + t_hit, np.nan)
    return depth, mask, px, fov, cx - half, cy - half


def _synthesize_stack(
    depth: np.ndarray, mask: np.ndarray, n_slices: int, z_step: float, dmin: float,
    seed: int, blur_per_slice: float = 1.1, texture_freq: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn a depth map into a focal stack with depth-dependent blur, using a
    *physical* slice spacing ``z_step`` shared across views.

    Slice k sits at physical depth ``dmin + k * z_step``; a pixel is in focus at
    the slice nearest its true depth. Returns (stack (Z,H,W) uint8, gt_slice).
    """
    rng = np.random.default_rng(seed)
    h, w = depth.shape
    gt_slice = np.full((h, w), np.nan, np.float32)
    gt_slice[mask] = (depth[mask] - dmin) / z_step

    yy, xx = np.mgrid[0:h, 0:w]
    shading = 0.5 + 0.5 * np.cos(texture_freq * 6 * (xx / w)) * np.cos(
        texture_freq * 6 * (yy / h)
    )
    noise = rng.normal(0.5, 0.18, (h, w))
    noise = np.clip(cv2_blur(noise, 1.0), 0, 1)
    aif = np.clip(0.35 * shading + 0.65 * noise, 0, 1)
    aif = np.where(mask, aif, 0.12)

    import cv2
    sigmas = np.linspace(0.0, blur_per_slice * (n_slices - 1), 12)
    bank = [aif if s == 0 else cv2.GaussianBlur(aif, (0, 0), max(s, 1e-3)) for s in sigmas]
    bank = np.stack(bank, axis=0)

    stack = np.empty((n_slices, h, w), np.float32)
    kstar = np.rint(np.nan_to_num(gt_slice, nan=-1)).astype(int)
    for k in range(n_slices):
        defocus = blur_per_slice * np.abs(k - kstar).astype(np.float32)
        defocus = np.where(mask, defocus, sigmas[-1])
        idx = np.clip(np.searchsorted(sigmas, defocus), 0, len(sigmas) - 1)
        stack[k] = np.take_along_axis(bank, idx[None], axis=0)[0]
    stack = (np.clip(stack, 0, 1) * 255).astype(np.uint8)
    return stack, gt_slice


def cv2_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    import cv2
    return cv2.GaussianBlur(img, (0, 0), sigma)


def generate(
    out_dir: str, views: list[str] | None = None, res: int = 256,
    n_slices: int = 40, seed: int = 0,
) -> dict:
    """Write a synthetic dataset to ``out_dir`` and return ground-truth handles.

    A single lateral pixel size and a single axial slice spacing are used for
    every view (fixed objective), so the per-view clouds differ only by a rigid
    transform plus an unknown axial offset, exactly as in real capture.
    """
    views = views or ["dorsal", "ventral", "anterior", "posterior", "left", "right"]
    os.makedirs(out_dir, exist_ok=True)
    mesh = make_specimen(seed=seed)
    gt_pcd = mesh.sample_points_uniformly(number_of_points=80_000)
    o3d.io.write_point_cloud(os.path.join(out_dir, "ground_truth.ply"), gt_pcd)

    # pass 1: render every view to find a common FOV and a common depth range
    raw = {}
    for name in views:
        depth, mask, _, _, _, _ = _orthographic_depth(
            mesh, NOMINAL_ORIENTATIONS[name], res=res
        )
        raw[name] = (depth, mask)
    fov = max(
        max(np.ptp(np.where(m)[1]), np.ptp(np.where(m)[0])) for _, m in raw.values()
    )
    # recompute with a true world FOV (use object extent, not pixel extent)
    fov = 1.15 * max(
        max(np.nanmax(d[m]) - np.nanmin(d[m]) for d, m in raw.values()),  # depth range
        2.2,  # lateral world size guard
    )
    depth_range = max(np.nanmax(d[m]) - np.nanmin(d[m]) for d, m in raw.values())
    z_step = depth_range / (n_slices - 1)

    gt_slices, px_used, true_poses = {}, None, {}
    for i, name in enumerate(views):
        R = NOMINAL_ORIENTATIONS[name]
        depth, mask, px, _, ox, oy = _orthographic_depth(mesh, R, res=res, fov=fov)
        px_used = px
        dmin = float(np.nanmin(depth[mask]))
        # true local->object pose: cloud point (u*px, v*px, slice*z_step) maps to
        # camera-frame (u*px+ox, v*px+oy, depth-dmin+dmin) then rotated by R
        Tloc = np.eye(4)
        Tloc[:3, 3] = [ox, oy, dmin]
        Tpose = np.eye(4)
        Tpose[:3, :3] = R
        true_poses[name] = Tpose @ Tloc
        stack, gt_slice = _synthesize_stack(
            depth, mask, n_slices, z_step=z_step, dmin=dmin, seed=seed + i
        )
        vdir = os.path.join(out_dir, name)
        os.makedirs(vdir, exist_ok=True)
        for k in range(n_slices):
            tifffile.imwrite(os.path.join(vdir, f"slice_{k:03d}.tif"), stack[k])
        gt_slices[name] = gt_slice
    return {
        "mesh": mesh, "gt_pcd": gt_pcd, "gt_slices": gt_slices,
        "px": px_used, "z_step": z_step, "views": views, "true_poses": true_poses,
    }
