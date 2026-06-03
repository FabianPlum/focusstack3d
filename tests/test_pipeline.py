"""End-to-end integration test on a small synthetic dataset.

Slower than the focus unit tests (renders six views and runs the joint solve),
so it uses a low resolution. It asserts the pipeline assembles a non-empty
merged cloud whose chamfer error to ground truth is within a loose gate.
"""

import numpy as np
import open3d as o3d
import pytest

from focusstack3d import (
    PipelineConfig,
    load_dataset_dir,
    run_pipeline,
    synthetic,
)


@pytest.fixture(scope="module")
def synthetic_dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    gt = synthetic.generate(str(out), res=120, n_slices=24, seed=3)
    return out, gt


def test_pipeline_assembles_merged_cloud(synthetic_dataset):
    data_dir, gt = synthetic_dataset
    views = load_dataset_dir(str(data_dir))
    for v in views:
        v.px_x = v.px_y = gt["px"]
        v.z_step = gt["z_step"]

    cfg = PipelineConfig(focus_method="sml", joint_rounds=4, confidence_percentile=55.0)
    result = run_pipeline(views, cfg)

    assert len(result.view_names) == 6
    assert result.merged is not None
    assert len(result.merged.points) > 1000
    # joint solve should make monotone-ish progress and end below where it began
    assert result.rmse_history
    assert result.rmse_history[-1] <= result.rmse_history[0]


def test_merged_cloud_matches_ground_truth(synthetic_dataset):
    data_dir, gt = synthetic_dataset
    views = load_dataset_dir(str(data_dir))
    for v in views:
        v.px_x = v.px_y = gt["px"]
        v.z_step = gt["z_step"]

    result = run_pipeline(views, PipelineConfig(joint_rounds=4, confidence_percentile=55.0))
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
    aligned = o3d.geometry.PointCloud(merged).transform(icp.transformation)
    d_m2g = np.asarray(aligned.compute_point_cloud_distance(gt_pcd))
    d_g2m = np.asarray(gt_pcd.compute_point_cloud_distance(aligned))
    diag = np.linalg.norm(gt_pcd.get_axis_aligned_bounding_box().get_extent())
    chamfer_pct = 100 * np.sqrt(((d_m2g**2).mean() + (d_g2m**2).mean()) / 2) / diag
    # loose gate: low-res synthetic is harder than the full validate.py run
    assert chamfer_pct < 12.0, f"chamfer {chamfer_pct:.2f}% too high"
