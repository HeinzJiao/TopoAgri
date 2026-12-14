#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Benchmark AI4SmallFarms M5 from normalized GPU patches to pixel-space predictions.

Run from the repository root on one L40, L40S, or A100. The report contains
per-batch timings, peak allocated memory, and parameter counts. Optionally
export the measured edge and parcel masks and the raw reconstructions.

    python -m scripts.benchmark_ai4smallfarms_m5 --checkpoint /path/to/m5.pth \
        --input-path /path/to/test/images --save-predictions
"""

import argparse
import json
import random
from pathlib import Path
from statistics import mean


MODEL_CONFIG = Path("config-files/topo_agri/ai4smallfarms_full_vmamba-s_m_vh-ldm_dualseg_jointlatent_edgehead_multicue_kl4_b8.yaml")
VAE_CONFIG = Path("config-files/autoencoder_kl_f4.yaml")
DDIM_STEPS = 200
EDGE_SCALE = 0.103377
VERTEX_SCALE = 0.084019
TIMING_KEYS = ("feature_ms", "diffusion_ms", "decode_ms", "total_ms")
TIMING_LABELS = ("Feature extraction & conditioning", "Diffusion sampling", "Latent decoding", "Total GPU inference")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained full M5 checkpoint with EMA weights.")
    parser.add_argument("--input-path", required=True, help="Test patch directory or a single 512 x 512 image.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark_ai4smallfarms_m5"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10, help="Number of unreported full inference batches.")
    parser.add_argument("--runs", type=int, default=40, help="Number of measured full batches, sampled without replacement.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for patch selection and sampling noise.")
    parser.add_argument("--save-predictions", action="store_true", help="Export measured predictions after timing each batch.")
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1 or args.batch_size < 1:
        parser.error("--warmup must be nonnegative and --runs and --batch-size must be positive.")
    return args


def load_detector(cfg, checkpoint_path):
    import torch
    from topomapper.upernet_detector_vh_m_ldm_dualseg_jointlatent_edgehead_multicue import (
        BuildingUPerNetDualSegJointLatentEdgeHeadMultiCueDetector,
    )
    from topomapper.utils.model_serialization import strip_prefix_if_present

    cfg.MODEL.BACKBONE.PRETRAINED = None  # The full checkpoint supplies the backbone.
    model = BuildingUPerNetDualSegJointLatentEdgeHeadMultiCueDetector(cfg, test=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = strip_prefix_if_present(checkpoint.get("model", checkpoint), "module.")
    if "model_ema" in checkpoint:
        state.update({"model_ema." + k: v for k, v in checkpoint["model_ema"].items()})
    model.load_state_dict(state, strict=True)
    model.model_ema.copy_to(model.model)
    model.use_ema = False  # The denoiser now holds the inference weights for all batches.
    del model.model_ema
    # Keep training-only heads on the CPU until strict checkpoint loading is complete.
    del model.auxiliary_head
    del model.mask_head, model.jloc_head, model.mask_aux_predictor, model.parcel_aux_predictor
    return model.eval().cuda()


def load_decoder():
    from omegaconf import OmegaConf
    from ldm.util import instantiate_from_config

    first_stage = OmegaConf.load(VAE_CONFIG).model.params.first_stage_config
    vae = instantiate_from_config(first_stage)
    # Keep the original AutoencoderKL.decode path (post_quant_conv and decoder).
    del vae.encoder, vae.quant_conv, vae.loss
    return vae.eval().cuda(), first_stage.params.ckpt_path


def parameter_counts(model, vae):
    modules = dict(model.named_children())
    denoiser = modules.pop("model")
    modules.update({"ddim." + key: module for key, module in denoiser.named_children()})
    modules.update({"vae." + key: module for key, module in vae.named_children()})
    counts = {}
    seen = set()
    for name, module in modules.items():
        count = 0
        for param in module.parameters():
            if id(param) not in seen:
                count += param.numel()
                seen.add(id(param))
        if count:
            counts[name] = count
    return counts


def infer_batch(images, model, vae, events):
    events[0].record()
    # The forward hook on cond_fuse_proj records events[1] before sample_log.
    output, _ = model.forward_test(images, sampler="ddim", ddim_steps=DDIM_STEPS)
    events[2].record()
    edge_mask, parcel_mask = output["edge_seg_mask"], output["parcel_seg_mask"]
    edge_latent, vertex_latent = output["edge_mask_latent_recon"], output["vertex_heatmap_latent_recon"]
    del output  # Release segmentation probabilities before the full-resolution decodes.
    edge = vae.decode(edge_latent.float() / EDGE_SCALE)
    vertex = vae.decode(vertex_latent.float() / VERTEX_SCALE)
    events[3].record()
    return edge_mask, parcel_mask, edge, vertex


def save_predictions(directory, names, predictions):
    import numpy as np
    from PIL import Image
    from scripts.infer_image import save_parcel_outputs

    for name, (edge_mask, parcel_mask, edge, vertex) in zip(names, zip(*predictions)):
        stem = Path(name).stem
        mask_dir = directory / "seg_mask_png"
        mask_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(edge_mask.cpu().numpy().astype(np.uint8)).save(mask_dir / f"{stem}.png")
        save_parcel_outputs(directory, stem, parcel_mask.cpu().numpy())
        for branch, recon in (("edge_mask_recon", edge), ("vertex_heatmap_recon", vertex)):
            folder = directory / "ddim" / branch
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / f"{stem}.npy", recon.cpu().numpy())


def main():
    args = parse_args()
    import torch
    from scripts.infer_image import ImageInferenceDataset, collect_input_images, collate_inference_batch
    from topomapper.config import cfg

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")
    gpu_name = torch.cuda.get_device_name()
    if not any(model in gpu_name.upper() for model in ("L40", "A100")):
        raise RuntimeError(f"Expected an NVIDIA L40, L40S, or A100, got {gpu_name}.")
    print(f"GPU: {gpu_name}", flush=True)
    settings = cfg.clone()
    settings.merge_from_file(str(MODEL_CONFIG))
    paths = collect_input_images(args.input_path)
    required = (args.warmup + args.runs) * args.batch_size
    if len(paths) < required:
        raise ValueError(f"Need {required} distinct patches for the requested batches, found {len(paths)}.")
    selected = random.Random(args.seed).sample(paths, required)
    dataset = ImageInferenceDataset(settings, selected)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_inference_batch)
    model = load_detector(settings, args.checkpoint)
    vae, vae_checkpoint = load_decoder()
    counts = parameter_counts(model, vae)
    torch.manual_seed(args.seed)

    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    for event in events:
        event.record()  # Initialize event handles before the first timed batch.

    def mark_condition_ready(module, inputs, output):
        events[1].record()

    hook = model.cond_fuse_proj.register_forward_hook(mark_condition_ready)
    batches = []
    with torch.no_grad():
        for index, (images, annotations) in enumerate(loader):
            names = [ann["filename"] for ann in annotations]
            if any((ann["height"], ann["width"]) != (512, 512) for ann in annotations):
                raise ValueError(f"Expected original 512 x 512 test patches in batch {names}.")
            images = images.cuda()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            predictions = infer_batch(images, model, vae, events)
            torch.cuda.synchronize()
            if index >= args.warmup:
                row = {"patches": names, "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
                for key, (start, end) in zip(TIMING_KEYS, ((0, 1), (1, 2), (2, 3), (0, 3))):
                    row[key] = events[start].elapsed_time(events[end])
                batches.append(row)
                if args.save_predictions:
                    save_predictions(args.output_dir, names, predictions)
            del predictions, images
    hook.remove()

    per_patch = {key: mean(row[key] for row in batches) / args.batch_size for key in TIMING_KEYS}
    peak_gib = max(row["peak_allocated_bytes"] for row in batches) / 1024**3
    report = {
        "model": "ai4smallfarms_M5",
        "model_config": str(MODEL_CONFIG),
        "model_checkpoint": str(args.checkpoint.resolve()),
        "denoiser_weights": "EMA",
        "vae_config": str(VAE_CONFIG),
        "vae_checkpoint": str(Path(vae_checkpoint).resolve()),
        "latent_divisors": {"edge": EDGE_SCALE, "vertex": VERTEX_SCALE},
        "ddim_steps": DDIM_STEPS,
        "gpu": gpu_name,
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "precision": "float32",
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "patch_size": [512, 512],
        "batch_size": args.batch_size,
        "warmup_batches": args.warmup,
        "measured_batches": args.runs,
        "seed": args.seed,
        "input_path": str(Path(args.input_path).resolve()),
        "warmup_patches": [Path(p).name for p in selected[:args.warmup * args.batch_size]],
        "parameters_by_module": counts,
        "model_params": sum(counts.values()),
        "mean_per_patch": per_patch,
        "peak_gpu_memory_allocated_gib": peak_gib,
        "per_batch": batches,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "benchmark.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nMeasurement | Result\n--- | ---")
    print(f"Model Params (M) | {sum(counts.values()) / 1e6:.3f}")
    print(f"DDIM Steps | {DDIM_STEPS}")
    for key, label in zip(TIMING_KEYS, TIMING_LABELS):
        print(f"{label} (ms/patch) | {per_patch[key]:.3f}")
    print(f"Peak GPU memory allocated (GiB) | {peak_gib:.3f}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
