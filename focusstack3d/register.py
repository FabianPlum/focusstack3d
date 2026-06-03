"""Pairwise rigid registration between two view clouds.

Strategy, in order of preference:
  1. start from the known nominal orientations (the strong prior for the 6-view
     cube-face capture) and refine with point-to-plane ICP;
  2. if that fitness is poor, fall back to a feature-based global alignment
     (FPFH + RANSAC, or Fast Global Registration) and refine again.

For genuinely low-overlap microscopy pairs a learned matcher such as
GeoTransformer or PREDATOR is the SOTA drop-in for step 2; the interface here
returns a 4x4 transform so such a matcher can be swapped in without touching the
multiview layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d

from .cloud import preprocess

reg = o3d.pipelines.registration


@dataclass
class PairResult:
    transform: np.ndarray          # 4x4 mapping source -> target
    fitness: float                 # fraction of source points with a match
    inlier_rmse: float
    information: np.ndarray        # 6x6 information matrix for pose-graph edges


def _centroid_init(source, target, init: np.ndarray) -> np.ndarray:
    """Given a rotation-bearing init, set its translation so the source centroid
    (after the init rotation) lands on the target centroid. Removes the bulk of
    the unknown axial offset before ICP."""
    T = init.copy()
    sc = np.asarray(source.get_center())
    tc = np.asarray(target.get_center())
    T[:3, 3] = tc - T[:3, :3] @ sc
    return T


def _icp_multiscale(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    init: np.ndarray,
    dists: list[float],
    point_to_plane: bool = True,
) -> reg.RegistrationResult:
    """Annealed ICP: refine through a schedule of shrinking correspondence
    distances so a coarse initial offset can still converge."""
    est = (
        reg.TransformationEstimationPointToPlane()
        if point_to_plane and source.has_normals() and target.has_normals()
        else reg.TransformationEstimationPointToPoint()
    )
    T = init
    res = None
    for d in dists:
        res = reg.registration_icp(
            source, target, d, T, est,
            reg.ICPConvergenceCriteria(max_iteration=60),
        )
        T = res.transformation
    return res


def _global_fpfh(
    src_down, tgt_down, src_f, tgt_f, voxel, method: str = "ransac"
) -> np.ndarray:
    dist = 1.5 * voxel
    if method == "fgr":
        res = reg.registration_fgr_based_on_feature_matching(
            src_down, tgt_down, src_f, tgt_f,
            reg.FastGlobalRegistrationOption(maximum_correspondence_distance=dist),
        )
        return res.transformation
    res = reg.registration_ransac_based_on_feature_matching(
        src_down, tgt_down, src_f, tgt_f, True, dist,
        reg.TransformationEstimationPointToPoint(False), 3,
        [
            reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            reg.CorrespondenceCheckerBasedOnDistance(dist),
        ],
        reg.RANSACConvergenceCriteria(4_000_000, 0.999),
    )
    return res.transformation


def register_pair(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel: float,
    init: np.ndarray | None = None,
    fitness_floor: float = 0.3,
    global_method: str = "ransac",
) -> PairResult:
    """Register ``source`` onto ``target``.

    ``init`` carries the nominal relative *rotation*; its translation is reset by
    centroid alignment. ICP is run coarse-to-fine so a large initial axial offset
    can converge. A feature-based global search is the fallback when the nominal
    start is too weak.
    """
    src_down, src_f = preprocess(source, voxel)
    tgt_down, tgt_f = preprocess(target, voxel)
    max_dist = 2.0 * voxel

    # annealing schedule from ~object scale down to the registration voxel
    extent = np.linalg.norm(tgt_down.get_axis_aligned_bounding_box().get_extent())
    dists = [max(extent * f, max_dist) for f in (0.5, 0.25, 0.1, 0.04)] + [max_dist]

    best = None
    if init is not None:
        T0 = _centroid_init(src_down, tgt_down, init)
        best = _icp_multiscale(src_down, tgt_down, T0, dists)

    if best is None or best.fitness < fitness_floor:
        T_global = _global_fpfh(src_down, tgt_down, src_f, tgt_f, voxel, global_method)
        refined = _icp_multiscale(src_down, tgt_down, T_global, dists)
        if best is None or refined.fitness > best.fitness:
            best = refined

    info = reg.get_information_matrix_from_point_clouds(
        src_down, tgt_down, max_dist, best.transformation
    )
    return PairResult(
        transform=np.asarray(best.transformation),
        fitness=float(best.fitness),
        inlier_rmse=float(best.inlier_rmse),
        information=np.asarray(info),
    )
