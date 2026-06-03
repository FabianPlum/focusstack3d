"""Multiview alignment: jointly solve for one rigid pose per view that minimises
the robust sum of 3D point-to-plane residuals over every overlapping pair. This
is the point-cloud analogue of bundle adjustment.

The core routine :func:`align_multiview` runs a damped Gauss-Newton solve over
all views at once (re-matching correspondences each round, annealing the match
distance). Crucially it carries a rotation-regularisation weight ``lambda_rot``:

  * large ``lambda_rot``  -> rotations are effectively locked to the supplied
    (gimbal) values and only the per-view translations are solved. This is the
    right setting when capture angles are known and reliable, and it avoids the
    tangential drift that wrecks independent pairwise registration on smooth,
    low-overlap surfaces;
  * smaller ``lambda_rot`` -> small rotation corrections are allowed, to absorb
    gimbal calibration error.

Solving all views in a single linear system each round removes the per-pair
rotational null space, so the assembly cannot fold the way sequential or purely
pairwise pose-graph methods do on featureless overlap bands.

A pose-graph variant (:func:`build_and_optimize`, :func:`joint_refine`) using
Open3D's Levenberg-Marquardt global optimisation is retained for reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .register import PairResult, register_pair

reg = o3d.pipelines.registration


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


@dataclass
class MultiviewResult:
    poses: list[np.ndarray]                       # absolute 4x4 pose per view
    merged: o3d.geometry.PointCloud
    edges: list[tuple[int, int, float]] = field(default_factory=list)  # i,j,fitness
    rmse_history: list[float] = field(default_factory=list)


def _invert(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    R = T[:3, :3]
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ T[:3, 3]
    return Ti


def _axis_angle_deg(Ti: np.ndarray, Tj: np.ndarray) -> float:
    """Angle between two views' optical axes (+Z of each camera frame)."""
    ai = Ti[:3, :3] @ np.array([0.0, 0.0, 1.0])
    aj = Tj[:3, :3] @ np.array([0.0, 0.0, 1.0])
    cos = float(np.clip(np.dot(ai, aj), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def build_and_optimize(
    clouds: list[o3d.geometry.PointCloud],
    nominal_poses: list[np.ndarray],
    voxel: float,
    neighbor_fitness: float = 0.4,
    max_correspondence_dist: float | None = None,
    max_pair_angle: float = 135.0,
) -> MultiviewResult:
    """Register all overlapping pairs and globally optimise the pose graph.

    ``nominal_poses`` are absolute initial poses per view (from the known
    capture geometry). Every unordered pair is attempted; pairs that refine to a
    fitness above ``neighbor_fitness`` become confident edges, the rest become
    uncertain edges so the optimiser can reject bad ones.
    """
    n = len(clouds)
    if max_correspondence_dist is None:
        max_correspondence_dist = 2.0 * voxel

    pose_graph = reg.PoseGraph()
    for p in nominal_poses:
        pose_graph.nodes.append(reg.PoseGraphNode(np.asarray(p)))

    edges: list[tuple[int, int, float]] = []
    for i, j in combinations(range(n), 2):
        # opposite faces share essentially no surface; skip them so a convex
        # specimen cannot produce a spurious symmetric "match"
        if _axis_angle_deg(nominal_poses[i], nominal_poses[j]) > max_pair_angle:
            continue
        # relative init: bring i into j's frame using the nominal absolute poses
        init_ij = _invert(nominal_poses[j]) @ nominal_poses[i]
        pr: PairResult = register_pair(clouds[i], clouds[j], voxel, init=init_ij)
        if pr.fitness < 0.05:
            continue  # no usable overlap between these two views
        uncertain = pr.fitness < neighbor_fitness
        pose_graph.edges.append(
            reg.PoseGraphEdge(
                i, j, pr.transform, pr.information, uncertain=uncertain
            )
        )
        edges.append((i, j, pr.fitness))

    option = reg.GlobalOptimizationOption(
        max_correspondence_distance=max_correspondence_dist,
        edge_prune_threshold=0.25,
        reference_node=0,
    )
    reg.global_optimization(
        pose_graph,
        reg.GlobalOptimizationLevenbergMarquardt(),
        reg.GlobalOptimizationConvergenceCriteria(),
        option,
    )

    poses = [np.asarray(node.pose) for node in pose_graph.nodes]
    merged = merge_clouds(clouds, poses)
    return MultiviewResult(poses=poses, merged=merged, edges=edges)


def nominal_centroid_init(
    clouds: list[o3d.geometry.PointCloud], nominal_poses: list[np.ndarray]
) -> list[np.ndarray]:
    """Initial absolute poses: nominal rotation, translation chosen so each
    view's centroid maps to the origin. Removes most of the unknown axial offset
    so the joint optimiser starts in the right basin."""
    init = []
    for c, P in zip(clouds, nominal_poses):
        R = np.asarray(P)[:3, :3]
        c0 = np.asarray(c.get_center())
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = -R @ c0
        init.append(T)
    return init


def _final_fitness(downs, poses, voxel, max_pair_angle):
    """Per-pair overlap fraction at the final poses, for reporting."""
    n = len(downs)
    world = [(poses[i][:3, :3] @ np.asarray(downs[i].points).T).T + poses[i][:3, 3]
             for i in range(n)]
    out = []
    for i, j in combinations(range(n), 2):
        if _axis_angle_deg(poses[i], poses[j]) > max_pair_angle:
            continue
        tree = cKDTree(world[j])
        dd, _ = tree.query(world[i], distance_upper_bound=2.0 * voxel)
        f = float(np.isfinite(dd).mean())
        if f > 0.02:
            out.append((i, j, f))
    return out


def align_multiview(
    clouds: list[o3d.geometry.PointCloud],
    init_poses: list[np.ndarray],
    voxel: float,
    rounds: int = 12,
    lambda_rot: float = 1.0e6,
    max_pair_angle: float = 135.0,
    huber_k: float = 3.0,
) -> MultiviewResult:
    """Joint multiview pose solve (the bundle-adjustment step).

    Damped Gauss-Newton over all views simultaneously, minimising the robust
    (Huber) sum of point-to-plane residuals on every overlapping pair, with
    correspondences re-matched each round and the match distance annealed from
    roughly scene scale down to the registration voxel.

    Parameters
    ----------
    init_poses
        Absolute initial pose per view (nominal rotation + centroid init).
    lambda_rot
        Rotation-regularisation weight. The default is large, i.e. rotations are
        locked to the supplied capture angles and only translations are solved.
        Lower it (e.g. 1e1-1e2) to permit small rotation corrections.
    """
    n = len(clouds)
    downs = [c.voxel_down_sample(voxel) for c in clouds]
    for d in downs:
        if not d.has_normals():
            d.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30)
            )
    poses = [np.asarray(p).copy() for p in init_poses]
    ploc = [np.asarray(d.points) for d in downs]
    nloc = [np.asarray(d.normals) for d in downs]

    extent = np.linalg.norm(
        merge_clouds(downs, poses).get_axis_aligned_bounding_box().get_extent()
    )
    schedule = np.geomspace(max(0.4 * extent, 4 * voxel), 2 * voxel, rounds)
    history: list[float] = []

    for dist in schedule:
        world = [(poses[i][:3, :3] @ ploc[i].T).T + poses[i][:3, 3] for i in range(n)]
        wn = [(poses[i][:3, :3] @ nloc[i].T).T for i in range(n)]
        H = np.zeros((6 * n, 6 * n))
        g = np.zeros(6 * n)
        for i in range(n):  # rotation regularisation toward current (gimbal) value
            H[6 * i:6 * i + 3, 6 * i:6 * i + 3] += lambda_rot * np.eye(3)

        residuals = []
        for i, j in combinations(range(n), 2):
            if _axis_angle_deg(poses[i], poses[j]) > max_pair_angle:
                continue
            tree = cKDTree(world[j])
            dd, idx = tree.query(world[i], distance_upper_bound=dist)
            m = np.isfinite(dd)
            if m.sum() < 10:
                continue
            pi, qj, nj = world[i][m], world[j][idx[m]], wn[j][idx[m]]
            r0 = np.einsum("kc,kc->k", nj, pi - qj)
            hk = huber_k * np.median(np.abs(r0)) + 1e-9
            w = np.where(np.abs(r0) <= hk, 1.0, hk / (np.abs(r0) + 1e-12))
            # point-to-plane Jacobian wrt se(3) update (omega, t): d r/d omega = p x n
            Ji = np.concatenate([np.cross(pi, nj), nj], axis=1)
            Jj = np.concatenate([np.cross(qj, nj), nj], axis=1)
            Wi, Wj = Ji * w[:, None], Jj * w[:, None]
            bi, bj = 6 * i, 6 * j
            H[bi:bi + 6, bi:bi + 6] += Wi.T @ Ji
            H[bj:bj + 6, bj:bj + 6] += Wj.T @ Jj
            H[bi:bi + 6, bj:bj + 6] += -(Wi.T @ Jj)
            H[bj:bj + 6, bi:bi + 6] += -(Wj.T @ Ji)
            g[bi:bi + 6] += -(Wi * r0[:, None]).sum(0)
            g[bj:bj + 6] += (Wj * r0[:, None]).sum(0)
            residuals.append(r0)

        # gauge fix: hold the reference view (node 0) fixed
        free = np.ones(6 * n, bool)
        free[0:6] = False
        Hf = H[np.ix_(free, free)] + 1e-9 * np.eye(6 * n - 6)
        dx = np.zeros(6 * n)
        dx[free] = np.linalg.solve(Hf, g[free])
        for i in range(n):
            dw, dt = dx[6 * i:6 * i + 3], dx[6 * i + 3:6 * i + 6]
            R = np.eye(3) + _skew(dw)
            U, _, Vt = np.linalg.svd(R)  # re-orthonormalise the small-angle update
            T = np.eye(4)
            T[:3, :3] = U @ Vt
            T[:3, 3] = dt
            poses[i] = T @ poses[i]
        if residuals:
            history.append(float(np.sqrt(np.mean(np.concatenate(residuals) ** 2))))

    edges = _final_fitness(downs, poses, voxel, max_pair_angle)
    merged = merge_clouds(clouds, poses)
    return MultiviewResult(poses=poses, merged=merged, edges=edges, rmse_history=history)


def merge_clouds(
    clouds: list[o3d.geometry.PointCloud], poses: list[np.ndarray]
) -> o3d.geometry.PointCloud:
    out = o3d.geometry.PointCloud()
    for pcd, T in zip(clouds, poses):
        out += o3d.geometry.PointCloud(pcd).transform(np.asarray(T))
    return out


def joint_refine(
    clouds: list[o3d.geometry.PointCloud],
    poses: list[np.ndarray],
    voxel: float,
    rounds: int = 3,
    max_pair_angle: float = 135.0,
) -> tuple[list[np.ndarray], list[float]]:
    """Outer-loop joint refinement: after the global solve, re-derive
    correspondences at the current poses and re-optimise. Tightens the fit and
    gives a concrete inter-cloud RMSE to report. Returns updated poses and the
    mean-pairwise-RMSE history."""
    n = len(clouds)
    downs = [c.voxel_down_sample(voxel) for c in clouds]
    for d in downs:
        if not d.has_normals():
            d.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30)
            )
    poses = [np.asarray(p).copy() for p in poses]
    history: list[float] = []

    for _ in range(rounds):
        pg = reg.PoseGraph()
        for p in poses:
            pg.nodes.append(reg.PoseGraphNode(p))
        rmses = []
        for i, j in combinations(range(n), 2):
            if _axis_angle_deg(poses[i], poses[j]) > max_pair_angle:
                continue
            init_ij = _invert(poses[j]) @ poses[i]
            res = reg.registration_icp(
                downs[i], downs[j], 2.0 * voxel, init_ij,
                reg.TransformationEstimationPointToPlane(),
                reg.ICPConvergenceCriteria(max_iteration=50),
            )
            if res.fitness < 0.05:
                continue
            info = reg.get_information_matrix_from_point_clouds(
                downs[i], downs[j], 2.0 * voxel, res.transformation
            )
            pg.edges.append(
                reg.PoseGraphEdge(
                    i, j, res.transformation, info,
                    uncertain=res.fitness < 0.4,
                )
            )
            rmses.append(res.inlier_rmse)
        if rmses:
            history.append(float(np.mean(rmses)))
        option = reg.GlobalOptimizationOption(
            max_correspondence_distance=2.0 * voxel,
            edge_prune_threshold=0.25, reference_node=0,
        )
        reg.global_optimization(
            pg, reg.GlobalOptimizationLevenbergMarquardt(),
            reg.GlobalOptimizationConvergenceCriteria(), option,
        )
        poses = [np.asarray(node.pose) for node in pg.nodes]
    return poses, history
