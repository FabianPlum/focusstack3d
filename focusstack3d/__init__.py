"""focusstack3d: automated multi-view focal-stack reconstruction.

Pipeline: focal stacks -> shape-from-focus depth -> per-view point clouds ->
nominal-init pairwise registration -> global pose-graph optimisation (the
bundle-adjustment-equivalent) -> joint refinement -> merged point cloud.
Meshing is out of scope by design.
"""

from .focus import shape_from_focus, focus_measure, DepthResult
from .cloud import depth_to_cloud, nominal_transform, NOMINAL_ORIENTATIONS
from .register import register_pair, PairResult
from .multiview import (
    align_multiview, build_and_optimize, joint_refine, merge_clouds,
    nominal_centroid_init, MultiviewResult,
)
from .io_stacks import ViewStack, load_dataset_dir, load_view_dir, load_lif
from .pipeline import run_pipeline, save_result, PipelineConfig, PipelineResult

__all__ = [
    "shape_from_focus", "focus_measure", "DepthResult",
    "depth_to_cloud", "nominal_transform", "NOMINAL_ORIENTATIONS",
    "register_pair", "PairResult",
    "build_and_optimize", "joint_refine", "merge_clouds", "MultiviewResult",
    "align_multiview", "nominal_centroid_init",
    "ViewStack", "load_dataset_dir", "load_view_dir", "load_lif",
    "run_pipeline", "save_result", "PipelineConfig", "PipelineResult",
]
