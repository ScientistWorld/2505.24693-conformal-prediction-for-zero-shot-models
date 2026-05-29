#!/usr/bin/env python3
"""Compute CLIP zero-shot logits for the EuroSAT reproduction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from data.eurosat import (
    EUROSAT_CLASSES,
    ensure_eurosat_extracted,
    eurosat_prompts,
    stratified_image_index,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="data/downloads/clip-vit-base-patch32")
    parser.add_argument("--eurosat-dir", default="data/downloads/eurosat")
    parser.add_argument("--output", default="checkpoints/eurosat_clip_logits.npz")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit-per-class", type=int, default=810)
    parser.add_argument("--subset-seed", type=int, default=2026)
    parser.add_argument("--max-images", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    image_root = ensure_eurosat_extracted(args.eurosat_dir)
    paths, labels = stratified_image_index(
        image_root, limit_per_class=args.limit_per_class, seed=args.subset_seed
    )
    if args.max_images is not None:
        paths = paths[: args.max_images]
        labels = labels[: args.max_images]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(model_dir, local_files_only=True)
    model = CLIPModel.from_pretrained(model_dir, local_files_only=True).to(device)
    model.eval()

    prompts = eurosat_prompts()
    with torch.no_grad():
        text_inputs = processor(text=prompts, return_tensors="pt", padding=True)
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        text_features = model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        batches: list[np.ndarray] = []
        for start in tqdm(range(0, len(paths), args.batch_size), desc="CLIP logits"):
            batch_paths = paths[start : start + args.batch_size]
            images = [Image.open(path).convert("RGB") for path in batch_paths]
            image_inputs = processor(images=images, return_tensors="pt")
            pixel_values = image_inputs["pixel_values"].to(device)
            image_features = model.get_image_features(pixel_values=pixel_values)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = model.logit_scale.exp() * image_features @ text_features.T
            batches.append(logits.detach().cpu().numpy().astype(np.float32))

    np.savez_compressed(
        output,
        logits=np.concatenate(batches, axis=0),
        labels=np.asarray(labels, dtype=np.int64),
        paths=np.asarray(paths),
        class_names=np.asarray(EUROSAT_CLASSES),
        prompts=np.asarray(prompts),
        model_id=np.asarray(["openai/clip-vit-base-patch32"]),
        limit_per_class=np.asarray([args.limit_per_class if args.limit_per_class else -1]),
        subset_seed=np.asarray([args.subset_seed]),
    )
    print(f"Wrote {output} with {len(paths)} examples and {len(EUROSAT_CLASSES)} classes")


if __name__ == "__main__":
    main()
