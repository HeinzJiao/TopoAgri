#!/bin/bash
# Generate edge supervision using the original PSLG and VAE pipelines.
# Usage from the repository root: bash scripts/prepare_iflytek_edge_width.sh 1
set -e

WIDTH="${1:?Usage: bash scripts/prepare_iflytek_edge_width.sh 1_or_4}"
case "$WIDTH" in
    1|4) ;;
    *) echo "Edge width must be 1 or 4." >&2; exit 1 ;;
esac

TRAIN_ROOT="../iFLYTEK/train"
MASK_ROOT="${TRAIN_ROOT}/edge_masks_w${WIDTH}_0255_augmented"
LATENT_ROOT="${TRAIN_ROOT}/edge_mask_w${WIDTH}_augmented_latent_kl-4"
BASE_LATENT_ROOT="${TRAIN_ROOT}/edge_mask_augmented_latent_kl-4"

# Preserve the baseline latent scale for each augmentation.
for AUG in rot0 flip_h flip_v; do
    if [ ! -s "${BASE_LATENT_ROOT}/${AUG}/scale_factor.txt" ]; then
        echo "Missing baseline scale: ${BASE_LATENT_ROOT}/${AUG}/scale_factor.txt" >&2
        exit 1
    fi
done


python data/coco_to_pslg_and_edge_gt.py \
    --coco_json_file ../iFLYTEK/annotations/train.json \
    --image_folder "${TRAIN_ROOT}/images" \
    --out_vis_folder "${TRAIN_ROOT}/edge_width_w${WIDTH}/vis_pslg" \
    --out_json_folder "${TRAIN_ROOT}/edge_width_w${WIDTH}/pslg_json" \
    --out_edge_mask_folder "${MASK_ROOT}/rot0" \
    --edge_mask_thickness "$WIDTH"

python data/convert_mask_01_0255.py \
    --root "${MASK_ROOT}/rot0" \
    --out_root "${TRAIN_ROOT}/masks_w${WIDTH}" \
    --mode 0255_to_01

python data/augment_heatmap_d4.py \
    --input_dir "${MASK_ROOT}/rot0" \
    --output_dir "$MASK_ROOT" \
    --transforms flip_h flip_v


for AUG in rot0 flip_h flip_v; do
    SCALE_FACTOR=$(cat "${BASE_LATENT_ROOT}/${AUG}/scale_factor.txt")
    PYTHONPATH=./:$PYTHONPATH python -u latent_encoder_accelerated.py \
        --config config-files/autoencoder_kl_f4.yaml \
        --input "${MASK_ROOT}/${AUG}" \
        --output_dir "${LATENT_ROOT}/${AUG}" \
        --type mask \
        --scale_factor "$SCALE_FACTOR" \
        --batch-size 4 \
        --num-workers 8
done
