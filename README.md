<div align="center">
  <h1>TopoAgri: Agricultural Parcel Delineation with Semantic-Guided Diffusion and Topologically Consistent Polygonization</h1>
  <p><strong>TopoAgri</strong> converts aerial imagery into agricultural parcel polygons with shared boundaries.</p>
  <p>
    <a href="https://arxiv.org/abs/2609.07520"><img src="https://img.shields.io/badge/arXiv-2609.07520-b31b1b" alt="arXiv 2609.07520"></a>
    <a href="https://huggingface.co/HeinzJiao/TopoAgri-AI4SmallFarms"><img src="https://img.shields.io/badge/Hugging%20Face-AI4SmallFarms-ffcc4d?logo=huggingface" alt="Hugging Face AI4SmallFarms weights"></a>
    <a href="https://huggingface.co/HeinzJiao/TopoAgri-iFLYTEK"><img src="https://img.shields.io/badge/Hugging%20Face-iFLYTEK-ffcc4d?logo=huggingface" alt="Hugging Face iFLYTEK weights"></a>
  </p>
</div>

> **Project status:** TopoAgri is under active development. We continue to improve the code, documentation and reproducibility of the experiments.

## Overview

This repository provides the implementation of [TopoAgri: Agricultural Parcel Delineation with Semantic-Guided Diffusion and Topologically Consistent Polygonization](https://arxiv.org/abs/2609.07520) by Weiqin Jiao, Xiaolong Zuo and Claudio Persello.

TopoAgri learns parcel and boundary semantics alongside a diffusion model that generates edge maps and vertex heatmaps in latent space. A watershed partition provides the initial shared boundary graph. The polygonizer snaps predicted vertices to this graph, simplifies each shared chain once, and extracts parcel faces. For large tiles, it first stitches the three raster predictions so that parcels can cross patch boundaries.

Both datasets use the same [tile polygonizer](tools/agricultural_parcel_extraction/v2_vertex_guided_polygonize/edge_prob_watershed_chain_pslg_polygonize.py).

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

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) in the active environment.

```bash
python -m pip install -U huggingface_hub
hf --help
```

Run the download command for your dataset from the repository root. The checkpoint and its companion files go into the corresponding model output directory.

```bash
hf download HeinzJiao/TopoAgri-AI4SmallFarms \
  --local-dir outputs/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8

hf download HeinzJiao/TopoAgri-iFLYTEK \
  --local-dir outputs/iflytek_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8
```

If you download only the PTH file from the Model Zoo, place it in the same directory shown above and create a one-line `last_checkpoint` file there containing the path to the PTH file relative to the repository root or its absolute path.

### Dataset configuration

Use Bash from the repository root. Select one dataset and keep the same shell for the commands below. With pretrained weights, skip preprocessing and training and go to [Testing](#testing) after setting the common paths.

The test images and tile-level COCO annotations are distributed separately. The lists below cover the 10 AI4SmallFarms tiles and 15 iFLYTEK tiles. For iFLYTEK, the patch directory and COCO image stem include `_offset`. The annotation and prediction JSON filenames omit it.

**AI4SmallFarms**

```bash
dataset=ai4smallfarms
data=../AI4SmallFarms
suffix=''
edge_scale=0.103377
vertex_scale=0.084019
places=(8_cambodia 12_cambodia 16_cambodia 21_cambodia 26_vietnam 27_vietnam 30_vietnam 46_vietnam 56_vietnam 58_cambodia)
```

**iFLYTEK**

```bash
dataset=iflytek
data=../iFLYTEK
suffix=_offset
edge_scale=0.105203
vertex_scale=0.085096
places=(CGDZ_8 CGDZ_10 CGHA_20 CGHA_21 CGHE_12 CGJC_22 CGJN_15 CGJQ_14 CGLY_17 CGMY_8 CGSG_18 CGSH_12 CGWH_17 CGZJ_21 CGZY_23)
```

**Common paths**

```bash
set -e
model="${dataset}_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8"
cfg="config-files/topo_agri/$model.yaml"
vae=config-files/autoencoder_kl_f4.yaml
exp="outputs/$model"
R="$exp/test_overlap_512_256"
G="$data/whole_Json"
D="$R/pred"
T=tools/agricultural_parcel_extraction
S=scripts/agricultural_parcel_extraction
F="$S/evaluation4Farms"
export PYTHONPATH="$PWD:$PWD/tools:$PWD/$T:$PWD/$T/v2_vertex_guided_polygonize:$PWD/$F/eval_ciou${PYTHONPATH:+:$PYTHONPATH}"
```

## Offline Data Preprocessing

For either dataset, start with RGB patches in `$data/train/images` and parcel annotations in `$data/annotations/train.json`. Generate two-pixel edges, parcel masks and vertex heatmaps, then encode the augmented edge and vertex targets with KL-f4.

```bash
train="$data/train"
edge="$train/edge_masks_w2_0255_augmented"
heat="$train/vertex_heatmaps_sigma-3_augmented"
python data/coco_to_pslg_and_edge_gt.py \
  --coco_json_file "$data/annotations/train.json" --image_folder "$train/images" \
  --out_vis_folder "$train/vis_pslg" --out_json_folder "$train/pslg_json" \
  --out_edge_mask_folder "$edge/rot0" --edge_mask_thickness 2 \
  --out_vertex_json_folder "$train/vertices"
python data/coco_to_mask.py --coco_json_file "$data/annotations/train.json" \
  --mask_output_folder "$train/parcel_masks_0255"
python data/convert_mask_01_0255.py --root "$edge/rot0" --out_root "$train/masks" --mode 0255_to_01
python data/convert_mask_01_0255.py --root "$train/parcel_masks_0255" --out_root "$train/parcel_masks" --mode 0255_to_01
python data/generate_vertex_heatmaps.py --json_dir "$train/vertices" --save_dir "$heat/rot0" --sigma 3
for folder in "$edge" "$heat"; do
  python data/augment_heatmap_d4.py --input_dir "$folder/rot0" --output_dir "$folder" --transforms flip_h flip_v
done
for aug in rot0 flip_h flip_v; do
  python latent_encoder_accelerated.py --config "$vae" --input "$edge/$aug" \
    --output_dir "$train/edge_mask_augmented_latent_kl-4/$aug" --type mask \
    --batch-size 4 --num-workers 8 --scale-samples 128
  python latent_encoder_accelerated.py --config "$vae" --input "$heat/$aug" \
    --output_dir "$train/heatmap_augmented_latent_kl-4/$aug" --type heatmap \
    --batch-size 4 --num-workers 8 --scale-samples 128
done
```

## Training

Run the command for the dataset you prepared. The configuration sets the checkpoint directory. Keep downloaded weights separate from new training runs.

**AI4SmallFarms**

```bash
python scripts/train_iter.py --config-file config-files/topo_agri/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8.yaml
```

**iFLYTEK**

```bash
python scripts/train_iter.py --config-file config-files/topo_agri/iflytek_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8.yaml
```

## Testing

### Patch inference

Use the [dataset configuration](#dataset-configuration) for the corresponding model. Each command processes all overlapping patches in each test tile with 200 DDIM steps. Use a fresh output directory when changing checkpoints. Random initialization of the diffusion sampler can cause small differences between runs.

**AI4SmallFarms**

```bash
checkpoint=$(cat "$exp/last_checkpoint")
test -f "$checkpoint"
for place in "${places[@]}"; do
  tile="$place"
  python scripts/infer_image_tiles.py --config-file "$cfg" --checkpoint "$checkpoint" \
    --input-path "../AI4SmallFarms/test_overlap_512_256/$tile" --output-dir "$R" \
    --sampler ddim --ddim-steps 200
done
```

**iFLYTEK**

```bash
checkpoint=$(cat "$exp/last_checkpoint")
test -f "$checkpoint"
for place in "${places[@]}"; do
  tile="${place}_offset"
  python scripts/infer_image_tiles.py --config-file "$cfg" --checkpoint "$checkpoint" \
    --input-path "../iFLYTEK/test_overlap_512_256/$tile" --output-dir "$R" \
    --sampler ddim --ddim-steps 200
done
```

### Latent decoding

Decode the edge and vertex predictions for the selected dataset. The scale factors in the dataset configuration correspond to the released weights. For newly trained models, check the scale factors saved by the encoder.

```bash
for place in "${places[@]}"; do
  tile="$place$suffix"
  python latent_decoder_accelerated.py --config "$vae" --type mask \
    --latent_dir "$R/ddim/edge_mask_latent_pt/$tile" --scale_factor "$edge_scale" \
    --npy_dir "$R/ddim/edge_mask_recon/$tile" --output_dir "$R/ddim/edge_mask_recon_vis/$tile" \
    --batch-size 8 --num-workers 8
  python latent_decoder_accelerated.py --config "$vae" --type heatmap \
    --latent_dir "$R/ddim/vertex_heatmap_latent_pt/$tile" --scale_factor "$vertex_scale" \
    --npy_dir "$R/ddim/vertex_heatmap_recon/$tile" --output_dir "$R/ddim/vertex_heatmap_recon_vis/$tile" \
    --batch-size 8 --num-workers 8
done
```

## Post-processing

### Stitch patch predictions

Both datasets use overlap averaging for edge probabilities and valid-region cropping for parcel masks and vertex heatmaps. For example, the first stitched tile is `8_cambodia` for AI4SmallFarms and `CGDZ_8_offset` for iFLYTEK.

```bash
masks="$R/stitched_tile_validcrop/parcel_mask_viz"
heatmaps="$R/ddim/stitched_tile_validcrop/vertex_heatmap_recon"
edges="$R/ddim/stitched_tile_overlapavg/edge_mask_recon"
vertices="$R/ddim/stitched_tile_validcrop/vertices"
mkdir -p "$D"
for place in "${places[@]}"; do
  tile="$place$suffix"
  python "$T/stitch_patch_predictions_to_tile_validcrop.py" --input-dir "$R/parcel_mask_viz" \
    --output-path "$masks" --tile_names "$tile" --suffix .png --margin 128
  python "$T/stitch_patch_predictions_to_tile_validcrop.py" --input-dir "$R/ddim/vertex_heatmap_recon" \
    --output-path "$heatmaps" --tile_names "$tile" --suffix .npy --margin 128
  python "$T/stitch_patch_predictions_to_tile_overlapavg.py" --input-dir "$R/ddim/edge_mask_recon" \
    --output-path "$edges" --tile_names "$tile" --suffix .npy --mask_patch_boundary_px 2
done
```

### Extract vertices and reconstruct polygons

Extract local maxima from the stitched heatmaps, partition the edge map with watershed and simplify shared boundary chains. The polygonizer uses the tile annotation to look up the image ID. It writes floating-point polygons to `$D/8_cambodia.json`, `$D/CGDZ_8.json` and the corresponding files for the other tiles.

```bash
python tools/extract_vertices_from_heatmap.py --input_dir "$heatmaps" --save_dir "$vertices" \
  --kernel_size 3 --threshold 0.5
for place in "${places[@]}"; do
  tile="$place$suffix"
  python "$T/v2_vertex_guided_polygonize/edge_prob_watershed_chain_pslg_polygonize.py" \
    --input_dir "$edges" --debug_file "$tile.npy" --vertex_json_folder "$vertices" \
    --parcel_mask_folder "$masks" --coco_gt_json "$G/$place.json" \
    --gaussian_sigma 1.0 --seed_threshold 0.1 --min_seed_area 1000 \
    --background_seed_min_area 16 --seed_parcel_threshold 0.5 --snap_mode global \
    --dist_thresh 5.0 --corner_eps 2.0 --angle_thresh_deg 0.1 \
    --disable_dense_ring_fallback --export_float --workers 8 --out_coco_json "$D/$place.json"
done
```

The commands export floating-point coordinates directly. The archived AI4SmallFarms predictions were exported from saved simplified graphs using [the replay script](tools/agricultural_parcel_extraction/v2_vertex_guided_polygonize/diagnostics/replay_simplified_graph.py).

## Evaluation

Use the full test split for each dataset. The commands read tile-level COCO annotations from `$G` and predictions from `$D`. To evaluate existing predictions, set `D` to the directory containing one JSON file per place. Image IDs must match the corresponding annotations.

### Pixel-level coverage

Report intersection over union (IoU) and boundary IoU (BIoU) as percentages. The same command also computes CIoU and N-ratio.

```bash
python "$F/eval_ciou/cIoU_fast.py" --gt-dir "$G" --pred-dir "$D" --places "${places[@]}"
```

### Geometric fidelity

Use the complexity-aware IoU (CIoU) and vertex count ratio (N-ratio) from the preceding command. Express CIoU as a percentage and retain N-ratio as a ratio. The standard evaluator unions polygon rings. Use `cIoU_fast_holeaware.py` only when the first ring is an exterior and all remaining rings are holes.

Compute polygon and line segment distance (PoLiS) and mean maximum tangent angle error (MTA) over the same tiles.

```bash
python "$F/eval_ciou/polis.py" --gt-dir "$G" --pred-dir "$D" --places "${places[@]}"
python "$F/eval_ciou/angle_eval.py" --gt-dir "$G" --pred-dir "$D" --places "${places[@]}" --workers 8
```

### Object-level correctness

Use `FINAL MACRO (mean over places)` for precision, recall and F1 at IoU thresholds of 0.50, 0.75 and 0.90. Report each score and its mean across thresholds as percentages.

```bash
python "$F/eval_coco_Json/eval_PRF1_whole_coco.py" --gt-root "$G" --pred-root "$D" \
  --places "${places[@]}" --iou-thrs 0.50 0.75 0.90 --score-thrs 0.0
```

### Parcel map topology

#### Internal topological validity

Count invalid polygons, overlapping polygon pairs and valid tiles. Report the summed pairwise overlap area in square pixels. Each run creates a new report directory.

```bash
reports=$(mktemp -d "$R/metrics.XXXXXXXX")
python "$S/audit_vector_topology.py" --pred "$D" --places "${places[@]}" \
  --workers 8 --output "$reports/audit"
cat "$reports/audit/summary.json"
```

#### Reference topological fidelity

Use the report directory created above. The summary aggregates shared boundary lengths across the full test set. Per-image values are available in `per_image.jsonl`.

```bash
python "$S/eval_strict_shared_edge_recall.py" --gt-dir "$G" --pred-dir "$D" \
  --places "${places[@]}" --iou-thresh 0.5 --min-shared-len 5 --tolerance 2 \
  --score-thresh 0 --output "$reports/strict_ser"
cat "$reports/strict_ser/summary.json"
```

| Metric | Field in `summary.json` |
| --- | --- |
| MBLR | `MBLR_pct` |
| SER<sub>matched</sub> | `SER_matched_pct` |
| SER | `SER_pct` |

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

We thank the B2PNet authors for providing the polygon stitching scripts for Table 12. TopoAgri builds on [ACPV-Net](https://github.com/HeinzJiao/ACPV-Net). We thank the authors of [HiSup](https://github.com/SarahwXU/HiSup), [LDPoly](https://github.com/HeinzJiao/LDPoly), [VMamba](https://github.com/MzeroMiko/VMamba), [Latent Diffusion](https://github.com/CompVis/latent-diffusion) and [MMCV](https://github.com/open-mmlab/mmcv), and the teams behind AI4SmallFarms and iFLYTEK.
