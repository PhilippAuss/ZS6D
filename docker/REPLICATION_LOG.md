---
venue: ICRA
year: 2024
repo: PhilippAuss__ZS6D
url: https://github.com/PhilippAuss/ZS6D
commit: f461f88
paper: "ZS6D: Zero-shot 6D Object Pose Estimation using Vision Transformers"
languages: Python
ros: "none for the evaluation (optional ROS 1 Noetic wrapper, not tested)"
upstream_docker: "Dockerfile (ROS Noetic wrapper), not built: the BOP evaluation does not need it"
replication_files: docker/Dockerfile.demo, docker/Dockerfile.demo.dockerignore, docker/Dockerfile.render, docker/run_lmo.sh, docker/render_templates.py, docker/lmo_inputs.py, docker/own_check.py, docker/check_install.py, docker/cfg_lmo_templates.json, docker/suggested_fixes.patch
base_image: pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime
gpu_required: "yes"
data: "downloaded: BOP LM-O (models, BOP'19 test images, 0.12 GB), DINO ViT-S/8 weights; templates rendered here (the authors' are not available)"
demo: "authors' evaluation script on the full LM-O BOP'19 list (200 images, 1445 targets) with the shipped and with ground-truth masks, scored with bop_toolkit"
run_command: "docker build -f docker/Dockerfile.demo -t zs6d-lmo:demo . && docker build -f docker/Dockerfile.render -t zs6d-lmo:render docker && bash docker/run_lmo.sh <data>"
result: partial
result_detail: "LM-O, full BOP'19 list, self-rendered templates: AR 0.289 with the shipped masks (paper 0.298 with CNOS masks, within 0.030); AR 0.425 with ground-truth visible masks (paper 0.527, outside 0.040); YCB-V and T-LESS not run"
fixes: "LM-O templates rendered with BlenderProc from the shipped poses; scene id added to the LM-O test keys; evaluation split per object (11 GB of descriptors otherwise); per-instance times set to -1 for bop_toolkit; submodule with ssh URL cloned by https; numba, fontconfig and Mesa EGL added; conda libffi bypassed"
image_size: 7.6 GB (plus 2.7 GB for the renderer)
build_minutes: 10
work_minutes: 355
date: "2026-12-27"
---

## Summary

ZS6D estimates object poses with a frozen DINO ViT and rendered templates; nothing is trained. The authors' preparation and
evaluation scripts were run unmodified on all of LM-O on a Quadro P3000 (6 GB). With the shipped masks the paper's main LM-O
number is reproduced (AR 0.289 against 0.298). With ground-truth masks the score rises, as in the paper, but only to 0.425
(+47 %) instead of 0.527 (+77 %). The criterion, fixed before the first evaluation, asked for both: `partial`.

## Repository

`prepare_templates_and_gt.py` (descriptors and object-coordinate maps of the templates), `evaluate_zs6d_bop.py` (BOP evaluation),
a ROS wrapper, test annotations with masks for LM-O, T-LESS and YCB-V, and template poses. The template images are missing.

## Steps

1. Dataset: the README's Google Drive link to the YCB-V templates returns 404, so templates must be rendered for any dataset.
   LM-O was chosen: complete, small, and the dataset of the paper's ablations.
2. Templates: 8 objects x 301 views from the shipped poses, with BlenderProc 2.6.2 and the lights, samples and masks of the authors'
   companion repository (haberger/ZS6D_template_rendering). The boxes of 2407 of 2408 masks agree with the shipped ones within 2 px
   (median 0). The exception is eggbox view 204, whose shipped box is 1 x 2 px.
   The default CPU denoiser was turned off (2 s per view); in a 5-view test this changed object pixels by about 1/255 on average.
3. Errors fixed: `/dev/shm` full (64 MB) while rendering; `No module named 'numba'`; `fontconfig not found`; vispy EGL
   `Could not create display` (conda's libffi hides the one Mesa needs).
4. Input fixes, in `docker/lmo_inputs.py`: the LM-O test keys hold only the image number, which the script would write as scene id;
   descriptors of all objects need about 11 GB of RAM, so the evaluation runs per object (instances are independent).
   bop_toolkit rejects different times within an image, so times are given as -1.
5. Scoring check: ground-truth poses give AR 1.0 in bop_toolkit and in the independent script.

## Result

| LM-O, 1445 targets | AR | VSD | MSSD | MSPD | paper AR | tolerance |
|---|---|---|---|---|---|---|
| shipped masks | 0.2890 | 0.1923 | 0.2499 | 0.4249 | 0.298 | 0.030: within |
| ground-truth visible masks | 0.4251 | 0.3055 | 0.3579 | 0.6119 | 0.527 | 0.040: outside |

The independent script (`own_check.py`, no bop_toolkit code) gives the same MSSD and MSPD to four decimals.

```
[demo] sam masks: AR 0.2890 (VSD 0.1923, MSSD 0.2499, MSPD 0.4249); paper 0.298
[demo] RESULT: PASS (tolerance 0.030)
[demo] gt masks: AR 0.4251 (VSD 0.3055, MSSD 0.3579, MSPD 0.6119); paper 0.527
[demo] RESULT: FAIL (tolerance 0.040)
```

The cause of the gap with ground-truth masks was not found in this first replication (later: probably the kind of mask, see "Test of this branch"). The encoded masks decode to the BOP masks with the authors' function.
Untested candidates: the paper does not say whether its ground-truth masks are the visible or the full silhouettes (visible used
here), and the authors' own templates and the code version behind the paper are unknown.

## How to reproduce

```
git clone -b osrr-docker https://github.com/OpenSourceRoboticsRepos/PhilippAuss__ZS6D.git
cd PhilippAuss__ZS6D
docker build -f docker/Dockerfile.demo -t zs6d-lmo:demo .
docker build -f docker/Dockerfile.render -t zs6d-lmo:render docker
bash docker/run_lmo.sh <data>     # about 12 GB in <data>; steps can be repeated or given one by one
```

About 20 min of rendering, 10 to 15 min of preparation and one hour per mask set on the P3000. Needs an NVIDIA GPU and network
access (dataset; BlenderProc fetches a small image library when rendering).

## Limitations / notes

- One run per mask set. k-means and RANSAC are not seeded by the authors, so scores vary slightly; the spread was not measured.
- That the shipped masks are the paper's CNOS masks is an assumption: the files call them `mask_sam`. 114 of 1517 instances have no
  mask and count as failures; the mean IoU of the others with the visible ground truth is 0.605.
- The shipped file gives one mask per annotated object, so the evaluation knows which objects are present.
- With `num_matched_templates` above 1, `evaluate_zs6d_bop.py` keeps the hypothesis closest to the ground-truth rotation. All
  shipped evaluation configurations use 1, as here, so these results are not affected.
- YCB-V, T-LESS, the ablations, the ROS wrapper, the notebooks and the upstream Dockerfile were not run.
- The `data` step of `run_lmo.sh` was not run as such: the same three files had been fetched and unpacked by hand.
- `work_minutes` is elapsed time and includes long waits for a shared GPU.

## Reviewer note (2026-12-27)

MSSD and MSPD were recomputed from the two result files with separate code: equal to four decimals for both mask sets.

## Test of this branch

Second computer, 2026-12-27, NVIDIA RTX 3090, 3 CPU cores. Everything was repeated from the start, also the download (`data` step) and the
rendering (8 to 10 min). The evaluation takes 20 to 40 min per mask set on this shared computer, almost all of it CPU time.

| LM-O, 1445 targets | AR, first computer | AR here | VSD | MSSD | MSPD | paper AR | criterion |
|---|---|---|---|---|---|---|---|
| shipped masks | 0.2890 | 0.2836 | 0.1866 | 0.2423 | 0.4220 | 0.298 | 0.030: met |
| ground-truth masks, visible part (`mask_visib`) | 0.4251 | 0.4219 | 0.3004 | 0.3558 | 0.6096 | 0.527 | 0.040: **not met** |
| ground-truth masks, whole silhouette (`mask`) | - | 0.5190 | 0.3723 | 0.4490 | 0.7356 | 0.527 | extra run, none |
| whole silhouettes, second run (final test) | - | 0.5160 | 0.3735 | 0.4487 | 0.7258 | 0.527 | extra run, none |

- **Final test, from a fresh clone of the branch**: both images built, installation check OK, then `render` (check of the existing images), `prepare`, `full` and
  `score`; the downloaded data and the rendered images of the first run were reused.
- **Extra run with the whole silhouettes.** Added after the first replication had failed the second criterion; the criterion stays as it was, and the
  demo still ends with FAIL for the visible masks. The expectation was written down before the run: between 0.45 and 0.53, and "probably the masks
  of the paper" if within 0.040 of 0.527. The differences are 0.008 and 0.011. An indication in the repository: every entry of the shipped T-LESS annotations has
  a field `mask_gt` with a path in the BOP folder `mask` (whole silhouettes). The LM-O and YCB-V files have no such field, so for LM-O this is not proven.
- **Spread.** The two computers differ by 0.005 (shipped masks) and 0.003 (visible masks). This contains the unseeded k-means and RANSAC,
  the GPU, and a new rendering of the templates. Two runs with the whole silhouettes on this computer,
  with the same templates, differ by 0.003.
- **Crops at the image border.** `make_quadratic_crop` divides the padding equally between both sides, but returns the offset of a crop that is
  padded only outside the image. With an object at the left border, box 40 x 100 px, a point at x = 20 is recovered at x = 5; the same
  on the other three sides. Inside the image the function is exact. With the corrected padding (`docker/suggested_fixes.patch`) all five cases are exact.
  Only the instances with such a crop were run again (111 of 1403 with the shipped masks, 95 of 1514 with the others). On those that are BOP targets:

  | masks | targets with a border crop | MSPD recall, released | corrected | AR of all 1445, released | corrected |
  |---|---|---|---|---|---|
  | shipped | 105 | 0.217 | 0.250 | 0.2836 | 0.2854 |
  | visible | 82 | 0.335 | 0.446 | 0.4219 | 0.4272 |
  | whole | 82 | 0.350 | 0.402 | 0.5190 | 0.5229 |

  One run each. The change of the total is as small as the spread between runs.
- **Several hypotheses.** Checked in the source: `evaluate_zs6d_bop.py` compares each hypothesis with `R_gts` and keeps the one with the smallest error.
  All shipped evaluation configurations have `num_matched_templates` 1, so there is nothing to choose, and no result here is affected.
- **Layers.** Section III of the paper takes the keys of layer 9 for template matching and of layer 11 for the local correspondences. The code, from its
  first commit, has 11 for matching and 9 for the correspondences. The code was used as released; the other order was not run.
- **Installation.** `opencv-python==4.9.0` (README and `environment.yml`) does not exist on PyPI, only 4.9.0.80: pip stops. The submodule `kmeans_pytorch`
  cannot be cloned without an SSH key for GitHub; with the https address it can. `numba` is in the README; it was missing only in the first version of our image.
- The Google Drive link to the YCB-V templates still returns 404 (one request).
- `docker/suggested_fixes.patch` applies to f461f88. It is not applied in the image. The conda environment itself was not built.

Changes to the scripts for this branch: the mask source `full`, neutral image and container names, and settings for the CPU and memory limits.
