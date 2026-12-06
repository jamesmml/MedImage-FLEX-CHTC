"""Populate the pinned ViT cache before any experiment timer starts."""

from __future__ import annotations

import argparse

from transformers import AutoImageProcessor, AutoModel

from experiments.vit_efficiency.common import MODEL_ID, MODEL_REVISION, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if config.model_id != MODEL_ID:
        raise ValueError("The prefetch model differs from the pinned experiment model.")
    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=True,
        use_fast=True,
    )
    model = AutoModel.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=True,
    )
    hidden_size = int(getattr(model.config, "hidden_size", -1))
    if hidden_size != 768:
        raise ValueError(f"Expected ViT-B hidden_size=768; found {hidden_size}.")
    if not processor.to_dict():
        raise ValueError("The pinned ViT image processor has an empty configuration.")
    print(f"Prefetched {MODEL_ID}@{MODEL_REVISION} (hidden_size={hidden_size}).")


if __name__ == "__main__":
    main()
