<div align="center">
  <h1>TopoAgri: Agricultural Parcel Delineation with Semantic-Guided Diffusion and Topologically Consistent Polygonization</h1>
  <p><strong>TopoAgri</strong> converts aerial imagery into agricultural parcel polygons with shared boundaries.</p>
  <p>
    <a href="https://arxiv.org/abs/2609.07520"><img src="https://img.shields.io/badge/arXiv-2609.07520-b31b1b" alt="arXiv 2609.07520"></a>
    <a href="https://huggingface.co/HeinzJiao/TopoAgri-AI4SmallFarms"><img src="https://img.shields.io/badge/Hugging%20Face-AI4SmallFarms-ffcc4d?logo=huggingface" alt="Hugging Face AI4SmallFarms weights"></a>
    <a href="https://huggingface.co/HeinzJiao/TopoAgri-iFLYTEK"><img src="https://img.shields.io/badge/Hugging%20Face-iFLYTEK-ffcc4d?logo=huggingface" alt="Hugging Face iFLYTEK weights"></a>
  </p>
</div>

## Overview

This repository provides the implementation of [TopoAgri: Agricultural Parcel Delineation with Semantic-Guided Diffusion and Topologically Consistent Polygonization](https://arxiv.org/abs/2609.07520) by Weiqin Jiao, Xiaolong Zuo and Claudio Persello.

*The codebase is being further refined for readability and usability.*

TopoAgri learns parcel and boundary semantics alongside a diffusion model that generates edge maps and vertex heatmaps in latent space. A watershed partition provides the initial shared boundary graph. The polygonizer snaps predicted vertices to this graph, simplifies each shared chain once, and extracts parcel faces. For large tiles, it first stitches the three raster predictions so that parcels can cross patch boundaries.

Both datasets and both output scales use the same [polygonizer](tools/postprocessing/polygonization/edge_prob_watershed_chain_pslg_polygonize.py).

## Model Zoo

| Training dataset | Checkpoint |
| --- | --- |
| AI4SmallFarms | [🤗 Hugging Face](https://huggingface.co/HeinzJiao/TopoAgri-AI4SmallFarms) |
| iFLYTEK | [🤗 Hugging Face](https://huggingface.co/HeinzJiao/TopoAgri-iFLYTEK) |

For inference, follow the [checkpoint setup](#topoagri-checkpoints) below. Additional training configurations for ablation studies are in [config-files/topo_agri](config-files/topo_agri).

## Environment Setup

Run commands from the repository root. Training and inference require Linux, an NVIDIA GPU and a CUDA toolkit compatible with the PyTorch build. The selective scan extension requires a C++ compiler and nvcc.

```bash
conda env create -f environment.yml
conda activate topoagri
python -m pip install --no-build-isolation mmcv==1.7.2
(cd kernels/selective_scan && python -m pip install --no-build-isolation .)
```

## Quick Check

```bash
python -c "import torch, mmcv, timm, shapely, selective_scan_cuda_oflex; print(torch.__version__, torch.version.cuda, shapely.__version__)"
python run.py --help
python -m unittest discover -s tests
```

## Datasets and Checkpoints

Place the two dataset directories beside the repository. The example shows the AI4SmallFarms layout. Use the same structure for iFLYTEK. The [dataset catalog](topomapper/config/paths_catalog.py) resolves the training and test paths.

```text
parent/
├── TopoAgri/
├── AI4SmallFarms/
│   ├── annotations/
│   │   ├── train.json
│   │   └── test.json
│   ├── train/images/
│   ├── test/images/
│   ├── test_overlap_512_256/
│   │   └── 8_cambodia/
│   │       └── 8_cambodia_Sx_0_Sy_0_Ex_512_Ey_512.png
│   └── whole_Json/
│       └── 8_cambodia.json
└── iFLYTEK/
    ├── annotations/
    ├── train/images/
    ├── test/images/
    ├── test_overlap_512_256/CGDZ_8_offset/
    └── whole_Json/CGDZ_8.json
```

Use RGB patches of 512 × 512 pixels. Keep image stems aligned with COCO file names. For tile inference, supply overlapping patches with stride 256. The four coordinate fields encode the patch extent in tile pixels. The iFLYTEK tile directory includes `_offset` and the annotation file omits it. The polygonizer reads the COCO image catalog to associate predictions with image IDs. The default parcel category ID is 100.

## Required Pretrained Weights

| Component | Download | Destination |
| --- | --- | --- |
| AutoencoderKL | [kl-f4 archive](https://ommer-lab.com/files/latent-diffusion/kl-f4.zip) | `models/first_stage_models/kl-f4/model.ckpt` |
| VMamba-S | [VSSM-Small](https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/vssm_small_0229_ckpt_epoch_222.pth) | `pretrained/vssm_small_0229_ckpt_epoch_222.pth` |

Extract the autoencoder archive before use.

### TopoAgri checkpoints

With the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) installed, run the command for your dataset from the TopoAgri repository root. Each command downloads the checkpoint and its companion files into the matching `OUTPUT_DIR`.

```bash
hf download HeinzJiao/TopoAgri-AI4SmallFarms \
  --local-dir outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8

hf download HeinzJiao/TopoAgri-iFLYTEK \
  --local-dir outputs/iflytek_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8
```

If you download only the PTH file from the Model Zoo, place it in the same directory shown above and create a one-line `last_checkpoint` file there containing the path to the PTH file relative to the repository root or its absolute path.

With the test data and pretrained components in place, go directly to [inference and topological reconstruction](#inference-and-topological-reconstruction). [run.py](run.py) uses the matching [configuration](config-files/topo_agri) and the default edge and vertex scales for each released checkpoint.

## Offline Data Preprocessing

```bash
python run.py ai4smallfarms prepare
python run.py iflytek prepare
```

The [runner](run.py) generates edge masks, parcel masks and vertex heatmaps from the training annotations. It uses the kl-f4 autoencoder to encode the edge and vertex targets and their augmented versions. Each training image needs matching masks and latent tensors under the following directories.

```text
train/
├── masks/
├── parcel_masks/
├── edge_mask_augmented_latent_kl-4/{rot0,flip_h,flip_v}/z/
└── heatmap_augmented_latent_kl-4/{rot0,flip_h,flip_v}/z/
```

The encoder estimates scales from up to 128 samples per augmentation and writes each estimate to `scale_factor.txt`. For a new training run, check the rot0 scales and pass the corresponding `--edge-scale` and `--vertex-scale` to both test stages.

## Training

```bash
python run.py ai4smallfarms train
python run.py iflytek train
```

The main runs use batch size 8. Each writes to `outputs/<configuration-stem>/`. To resume, run `PYTHONPATH=. python scripts/train_iter.py --config-file <path-to-yaml> --resume` with the original configuration.

## Inference and Topological Reconstruction

### Patch level

```bash
python run.py ai4smallfarms patch-test
python run.py ai4smallfarms patch-post
python run.py iflytek patch-test
python run.py iflytek patch-post
```

The test stage runs 200 DDIM steps and decodes edge and vertex latents. The post-processing stage writes one COCO prediction list to `outputs/<configuration-stem>/patch/pred.json` in patch-local pixel coordinates.

### Tile level

```bash
python run.py ai4smallfarms tile-test
python run.py ai4smallfarms tile-post
python run.py iflytek tile-test
python run.py iflytek tile-post
```

By default these commands process all available tile folders. To run one tile, pass the same selection to both stages.

```bash
python run.py iflytek tile-test --tiles CGDZ_8_offset
python run.py iflytek tile-post --tiles CGDZ_8_offset --workers 4
```

Patch-level predictions are stitched into tile-level maps before polygonization. The resulting parcel polygons are saved to `outputs/<configuration-stem>/tile/pred/<place>.json` in tile pixel coordinates.

### Reusing Decoded Predictions

To reuse decoded predictions, pass `--output /path/to/predictions` to a post-processing command. This directory must contain `parcel_mask_viz/*.png`, `ddim/edge_mask_recon/*.npy` and `ddim/vertex_heatmap_recon/*.npy`. For tiles, each of these three directories contains one subdirectory per tile. The same flag selects the output location during testing. Intermediate files are retained.

### Post-processing code

Run the commands above from the repository root. The [post-processing tools](tools/postprocessing) are organized by task:

- [Stitching](tools/postprocessing/stitching) averages overlapping edge predictions and crops the parcel masks and vertex heatmaps to their valid regions.
- [Polygonization](tools/postprocessing/polygonization) partitions the edge map and simplifies shared boundary chains. Both patch and tile pipelines use the same graph routines.
- [Ablations](tools/postprocessing/ablation) include independent contours, Douglas–Peucker simplification and the [skeleton graph](tools/postprocessing/ablation/skeleton_graph) for Table 11. The [B2PNet stitching scripts](tools/postprocessing/ablation/b2pnet_stitching) merge patch polygons for Table 12.

## Evaluation

For optional failure-case plots, install rasterio with `python -m pip install rasterio`. Use the [evaluation scripts](scripts/agricultural_parcel_extraction) for instance metrics, shared edge recall and topology audits. For example, after running AI4SmallFarms inference, evaluate the patch predictions and one tile with the following commands.

```bash
EXP=outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8
EVAL=scripts/agricultural_parcel_extraction
python "$EVAL/eval_PRF1_patch_coco.py" --gt-file ../AI4SmallFarms/annotations/test.json --dt-file "$EXP/patch/pred.json"
python "$EVAL/evaluation4Farms/eval_goc_guc_gtc_tiles.py" --gt-dir ../AI4SmallFarms/whole_Json --pred-dir "$EXP/tile/pred" --places 8_cambodia --output "$EXP/tile/metrics.json"
```

For iFLYTEK, use its experiment folder and annotation directories, and pass the place name without `_offset` to the tile evaluator.

## Citation

If you use TopoAgri in your research, please cite our [paper](https://arxiv.org/abs/2609.07520).

```bibtex
@misc{jiao2026topoagri,
  title={TopoAgri: Agricultural Parcel Delineation with Semantic-Guided Diffusion and Topologically Consistent Polygonization},
  author={Jiao, Weiqin and Zuo, Xiaolong and Persello, Claudio},
  year={2026},
  eprint={2609.07520},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2609.07520}
}
```

## Related Research

| Paper | Venue | Focus | Resources |
| --- | --- | --- | --- |
| **ACPV-Net** | CVPR 2026 | All-class polygonal vectorization for seamless vector map generation. | [Paper](https://arxiv.org/abs/2603.16616) · [Code](https://github.com/HeinzJiao/ACPV-Net) |
| **LDPoly** | ISPRS 2025 | Latent diffusion for polygonal road outline extraction in topographic mapping. | [Paper](https://doi.org/10.1016/j.isprsjprs.2025.10.005) · [Code](https://github.com/HeinzJiao/LDPoly) · [Data and Weights](https://drive.google.com/drive/folders/1jsjuZxFdU9a8q-m0TNCj1MfX9rixTYJl?usp=sharing) · [Demo](https://colab.research.google.com/drive/1IW5AGfn3w3y9wSquYgXolGhcVwIWkoNd#scrollTo=eval_run) |
| **RoIPoly** | ISPRS 2025 | RoI query-based building polygon extraction with logit-guided vertex interaction. | [Paper](https://doi.org/10.1016/j.isprsjprs.2025.03.030) · [Code](https://github.com/HeinzJiao/RoIPoly) |
| **PolyR-CNN** | ISPRS 2024 | End-to-end polygonal building outline extraction with efficient RoI-based modeling. | [Paper](https://doi.org/10.1016/j.isprsjprs.2024.10.006) · [Code](https://github.com/HeinzJiao/PolyR-CNN) |

## Acknowledgements

TopoAgri builds on [ACPV-Net](https://github.com/HeinzJiao/ACPV-Net). We thank the authors of [HiSup](https://github.com/SarahwXU/HiSup), [LDPoly](https://github.com/HeinzJiao/LDPoly), [VMamba](https://github.com/MzeroMiko/VMamba), [Latent Diffusion](https://github.com/CompVis/latent-diffusion) and [MMCV](https://github.com/open-mmlab/mmcv), and the teams behind AI4SmallFarms and iFLYTEK.
