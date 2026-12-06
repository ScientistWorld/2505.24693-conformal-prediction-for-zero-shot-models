#!/usr/bin/env python3
"""Compute CLIP zero-shot logits for every EuroSAT image.

Output (``--output``, npz): ``logits`` (27000, 10) float32 temperature-scaled
cosine similarities (paper Eq. 1), ``labels`` (27000,), ``paths`` (relative
image paths), ``prompts`` and ``model``. These logits are the fixed black-box
inputs of the conformal problem; the gym's train/test pools are cut from them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor

from data.eurosat import ensure_eurosat_extracted, eurosat_prompts, full_image_index


class _Images(Dataset):
    def __init__(self, root: Path, paths: list[str]):
        self.root = root
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.root / self.paths[idx]) as img:
            return img.convert("RGB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--eurosat-dir", default="data/downloads/eurosat")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = ensure_eurosat_extracted(args.eurosat_dir)
    paths, labels = full_image_index(root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(args.model_dir, local_files_only=True)
    model = CLIPModel.from_pretrained(args.model_dir, local_files_only=True).to(device).eval()

    prompts = eurosat_prompts()

    def collate(images):
        return processor(images=images, return_tensors="pt")["pixel_values"]

    loader = DataLoader(
        _Images(root, paths),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate,
    )
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        text = processor(text=prompts, return_tensors="pt", padding=True)
        text = {k: v.to(device) for k, v in text.items()}
        text_features = model.get_text_features(**text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        scale = model.logit_scale.exp()
        for done, pixel_values in enumerate(loader):
            feats = model.get_image_features(pixel_values=pixel_values.to(device))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append((scale * feats @ text_features.T).float().cpu().numpy())
            if done % 20 == 0:
                print(f"  {sum(len(c) for c in chunks)}/{len(paths)} images", flush=True)

    logits = np.concatenate(chunks, axis=0).astype(np.float32)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        logits=logits,
        labels=np.asarray(labels, dtype=np.int64),
        paths=np.asarray(paths, dtype="U64"),
        prompts=np.asarray(prompts, dtype="U128"),
        model=np.asarray(Path(args.model_dir).name, dtype="U64"),
    )
    acc = float((logits.argmax(1) == np.asarray(labels)).mean())
    print(f"Wrote {output}: {logits.shape}, zero-shot accuracy {100 * acc:.2f}%")


if __name__ == "__main__":
    main()
