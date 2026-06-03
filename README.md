# focusstack3d

Automated 3D reconstruction from **multi-view focal stacks**: the case where a
specimen is photographed from a handful of orientations (sides, dorsal, ventral)
under a microscope, each orientation captured as a focus stack of ~40 slices,
with no camera calibration and only partial overlap between views.

Instead of treating this as structure-from-motion (which struggles here: near
orthographic views, near-zero feature overlap, focus stacking that breaks the
pinhole model), it treats each view as a **2.5D range image** recovered by
shape-from-focus, then solves for the rigid pose of each view jointly so the
clouds agree in 3D. Meshing is intentionally out of scope; the output is a
merged, registered point cloud.

Pipeline:

```
focal stacks ->  shape-from-focus depth + all-in-focus  (per view)
             ->  back-project to per-view point cloud
             ->  seed each view at its (known) capture orientation
             ->  joint multiview pose solve  [the bundle-adjustment step]
             ->  merged point cloud
```


## Why this design

**Per-view depth (shape-from-focus).** The standard recipe is a focus measure
per pixel per slice, take the slice of maximum response as depth, refine to
sub-slice precision by fitting a Gaussian to the response around the peak (Nayar
and Nakagawa). The default focus measure is the Sum-Modified-Laplacian, the
usual choice in optical microscopy because it is a second-derivative operator
where opposing gradients do not cancel. Tenengrad, Brenner and local variance
are provided as alternatives. Learned shape-from-focus exists (DDFF, variational
depth-from-focus, recent recurrent and transformer variants) and tends to help
on low-texture or short stacks, but it needs training data that transfers to the
target optics, so the classical measure is the robust default here.

**Registration is the hard part, and it is not a matcher problem.** With six
near-orthographic views and thin overlap, SuperPoint/LightGlue/LoFTR-style 2D
matching has very little to bite on, and the missing triangulation constraints
mean a sparse SfM solver is poorly conditioned. The useful structure is that the
**capture orientations are approximately known** (the scAnt gimbal reports its
angles; a manual rig still knows roughly which face is which). That converts a
near-hopeless global search into a local refinement.

**The joint solver.** Independent pairwise registration of smooth, low-overlap
surfaces is unreliable: point-to-plane ICP slides tangentially along a
featureless overlap band, so each pair can look well aligned while the global
assembly folds. The solver here instead does a damped Gauss-Newton step over
**all views at once** each round (correspondences re-matched, match distance
annealed from roughly scene scale down to the registration voxel), minimising
the robust (Huber) sum of point-to-plane residuals across every overlapping
pair. Solving all poses in one linear system removes the per-pair rotational
null space, so the assembly cannot fold.

A single weight `lambda_rot` controls how much the rotations may move:

* **large** (default): rotations are locked to the supplied capture angles and
  only the per-view translations are solved. Correct when the angles are
  reliable, and the most robust setting on smooth specimens.
* **smaller** (e.g. 1e1 to 1e2): allows small rotation corrections to absorb
  gimbal calibration error.

Where learned methods slot in: for genuinely blind, low-overlap pairs the
state of the art is learned registration (GeoTransformer, PREDATOR, SE3ET) or
feed-forward pose/pointmap models (MASt3R-SfM, VGGT). `register_pair` returns a
4x4 transform, so any of these can replace the feature-based fallback without
touching the multiview layer. They are pretrained on scene-scale data, so expect
to fine-tune for micro-scale objects.


## Install

```bash
pip install -e .            # core
pip install -e ".[lif,viz]" # + Leica .lif reading and matplotlib figures
```

Core dependencies: numpy, scipy, opencv-python, open3d, tifffile.


## Usage

### Input layout

A directory with one sub-directory per view, each holding the slices as numbered
image files (TIFF/PNG):

```
beetle_views/
  dorsal/    slice_000.tif ... slice_039.tif
  ventral/   ...
  anterior/  ...
  posterior/ ...
  left/      ...
  right/     ...
```

The sub-directory names are matched (case-insensitive, substring) against the
built-in nominal orientations `dorsal, ventral, anterior, posterior, left,
right`, which seed the capture poses. Names that do not match start at identity
and rely on the solve; for a custom rig, pass your own `nominal_poses`.

### Command line

```bash
# directory of TIFF stacks; give the physical pixel size and slice spacing
python -m focusstack3d run \
    --input beetle_views --output beetle_recon \
    --px 0.45 --z-step 2.0 --units um

# Leica .lif (voxel size read from metadata)
python -m focusstack3d run --lif beetle.lif --output beetle_recon

# generate a synthetic validation dataset
python -m focusstack3d synth --output /tmp/synth
```

Key options:

* `--px`, `--z-step`: lateral pixel size and axial slice spacing. Only their
  ratio and global consistency matter for assembly; absolute scale just sets the
  output units. With a fixed objective these are identical for all views.
* `--z-sign {+1,-1}`: whether increasing slice index moves away from or toward
  the objective. Flip it if a view comes out mirrored in depth.
* `--lambda-rot`: see above. Default locks rotations.
* `--confidence-percentile`: foreground threshold on the focus response. Raise
  it if background creeps into the clouds, lower it if thin structures are lost.
* `--focus-method {sml,tenengrad,brenner,variance}`.

### Python API

```python
from focusstack3d import load_dataset_dir, run_pipeline, save_result, PipelineConfig

views = load_dataset_dir("beetle_views", px_x=0.45, px_y=0.45, z_step=2.0)
cfg = PipelineConfig(focus_method="sml", lambda_rot=1e6, confidence_percentile=60)
result = run_pipeline(views, cfg)
save_result(result, "beetle_recon")   # merged.ply + per-view PLYs

# inspect
result.poses           # 4x4 absolute pose per view
result.rmse_history    # joint-solve residual per round
result.edges           # per-pair overlap fraction at the final poses
```

Custom capture angles (e.g. exact scAnt gimbal angles) override the defaults:

```python
import numpy as np
cfg = PipelineConfig(nominal_poses={
    "view_0": np.eye(4),
    "view_1": some_4x4_pose,
    # ...
})
```


## Validation

`validate.py` builds a synthetic specimen (a lumpy, asymmetric blob), renders
six orthographic views, synthesises a focal stack per view with depth-dependent
blur using a single shared pixel size and slice spacing, then runs the full
pipeline and scores it against ground truth. This is a deliberately hard case:
the surface is smooth and near-convex with thin, low-texture overlap and a large
unknown axial offset per view (arguably harder than real arthropod data, which
has legs, setae and concavities that give registration far more to lock onto).

Representative result (six views, 40 slices, 220 px):

* shape-from-focus depth RMSE: ~0.7 slices on the four broad views, ~3 slices on
  the two views looking down the long body axis (few foreground pixels, steep
  depth);
* merged cloud vs ground truth, after a global rigid alignment: chamfer RMSE
  ~5.5% of the object diagonal, monotone joint-solve convergence.

```bash
python validate.py   # writes depth_maps.png and merged_cloud.png to ../work
```


## Limitations and next steps

* **Blind alignment** (no usable capture angles) is the genuinely hard regime
  and is where the learned registration / feed-forward pose models above belong.
* **Smooth, textureless specimens** give weak focus and weak overlap features;
  expect the side/axial views to be the worst.
* **Focus breathing / entrance-pupil shift** is not modelled. A real macro stack
  has a slight magnification change through the stack; for high-precision metric
  work this should be corrected before back-projection.
* **Outliers** at mask edges survive into the clouds; a statistical-outlier or
  radius filter before saving is a cheap improvement.
* **No meshing** by design. Poisson or a splat fit on the merged, oriented cloud
  is the natural next stage.
