# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What it is

PALNet (Liu, Li et al., *Depth Based Semantic Scene Completion With Position Importance Aware Loss*,
RA-L 2020, arXiv 2001.10709): from one depth image, predict a 60x36x60 voxel grid with 12 labels
(empty + 11 classes). The repository has the network and its evaluation, not the training code or the PA-Loss.

## Files

- `test.py`: loads the checkpoint (`state_dict_G`), runs the test set, prints completion P/R/IoU and class IoU. CUDA only.
- `models/PALNet.py`: depth stream (2D) projected to 3D with `torch_scatter.scatter_max`, TSDF stream (3D), shared layers.
- `SscDataLoader.py`: `NYUv2Dataset`; per sample `<name>.bin` (camera pose, RLE labels), `<name>.png` (depth * 8000), `<name>.npz` (`tsdf`).
- `SscMetrics.py`: metrics, averaged per image.

## Pitfalls

- `test.py` imports `sscMetrics`, the file is `SscMetrics.py`: on Linux a link or copy is needed (the Dockerfile makes it).
- Python 2.7 only: `_downsample_label` uses `/` as integer division; under Python 3 the labels are wrong without an error.
- The Google Drive archive has `<name>_voxels.npz` (preprocessed arrays), a layout this loader does not read.
  `docker/fetch_data.py` builds the expected layout from it and from the SSCNet archive.
- The released checkpoint has `module.` before every name (saved from `DataParallel`) and `test.py` does not load it;
  `docker/fetch_data.py` writes `PALNet_weights.pth.tar` without the prefix.
- The metrics differ from SSCNet's script (per-image class IoU; completion on surface and occluded voxels).

## Docker

`Dockerfile`: two stages (compile `torch_scatter` 1.0.4 with nvcc 9.0; run on Python 2.7 and PyTorch 0.4.1 cu90).
Usage is in its header. `docker/run_demo.sh` runs `test.py` through `docker/run_and_save.py` (keeps the predictions)
(through `docker/device.py`, which uses the CPU if CUDA 9.0 does not support the GPU; `DEVICE=auto|cpu|gpu`, `EVERY=27` for 25 images)
and then `docker/evaluate.py` (second computation of the metrics, comparison with Table II of the paper).

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/unilaux__palnet:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/unilaux__palnet:demo osrr/unilaux__palnet:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).
