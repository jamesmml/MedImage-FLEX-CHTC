"""Run five-fold end-to-end ViT fine-tuning on the matched CHTC cohort."""

from __future__ import annotations

import argparse
import gc
import itertools
import platform
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

from experiments.vit_efficiency import SCHEMA_VERSION
from experiments.vit_efficiency.common import (
    MODEL_REVISION,
    canonical_sha256,
    collect_condor_metadata,
    inner_train_validation_indices,
    load_config,
    make_run_dir,
    prepare_dataset,
    result_identity,
    save_npz_atomic,
    seed_everything,
    select_datasets,
    validate_label_coverage,
    validate_oof_coverage,
    write_json_atomic,
)
from scripts.data_audit import ordered_ids_sha256
from scripts.provenance import build_run_provenance


class ImageIndexDataset(Dataset):
    def __init__(self, image_paths: list[str], labels: np.ndarray, indices: np.ndarray):
        self.image_paths = image_paths
        self.labels = np.asarray(labels)
        self.indices = np.asarray(indices, dtype=int)
        if not len(self.indices):
            raise ValueError("ImageIndexDataset cannot be empty.")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        index = int(self.indices[position])
        with Image.open(self.image_paths[index]) as image:
            rgb = image.convert("RGB")
        return rgb, self.labels[index], index


class ProcessorCollator:
    def __init__(self, processor, is_multilabel: bool):
        self.processor = processor
        self.is_multilabel = is_multilabel

    def __call__(self, batch):
        images, labels, indices = zip(*batch)
        pixel_values = self.processor(images=list(images), return_tensors="pt")[
            "pixel_values"
        ]
        label_dtype = torch.float32 if self.is_multilabel else torch.long
        return (
            pixel_values,
            torch.as_tensor(np.asarray(labels), dtype=label_dtype),
            torch.as_tensor(indices, dtype=torch.long),
        )


class ViTClassifier(nn.Module):
    def __init__(self, model_id: str, num_labels: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_id,
            revision=MODEL_REVISION,
            trust_remote_code=True,
        )
        self.classifier = nn.Linear(int(self.encoder.config.hidden_size), num_labels)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(pixel_values=pixel_values)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None or pooled.ndim != 2:
            raise ValueError("Pinned ViT must return a two-dimensional pooler_output.")
        return self.classifier(pooled)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run matched five-fold end-to-end ViT fine-tuning on CHTC."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", choices=("ham10000", "chexpert"))
    parser.add_argument(
        "--pilot-fold",
        type=int,
        choices=range(5),
        help=(
            "Run tuning only for one outer-training fold. The outer test fold is never "
            "evaluated and the result cannot be used by the summary script."
        ),
    )
    parser.add_argument("--output-root")
    return parser


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _validate_model_device(model: nn.Module, device: torch.device) -> None:
    parameter_device = next(model.parameters()).device
    if parameter_device != device or device.type != "cuda":
        raise RuntimeError(
            f"Fine-tuning model parameters are on {parameter_device}, expected {device}."
        )


def _loader(prepared, indices, processor, batch_size, workers, shuffle, seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        ImageIndexDataset(prepared.image_paths, prepared.labels, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=True,
        collate_fn=ProcessorCollator(processor, prepared.is_multilabel),
    )


def _loss_function(
    labels: np.ndarray, is_multilabel: bool, num_labels: int, device: torch.device
):
    values = np.asarray(labels)
    validate_label_coverage(
        values, is_multilabel, "fine-tuning training split", num_labels
    )
    if is_multilabel:
        positive = values.sum(axis=0).astype(float)
        negative = len(values) - positive
        weights = torch.as_tensor(negative / positive, dtype=torch.float32, device=device)
        return nn.BCEWithLogitsLoss(pos_weight=weights)
    counts = np.bincount(values.astype(int), minlength=num_labels)
    weights = len(values) / (num_labels * counts.astype(float))
    return nn.CrossEntropyLoss(
        weight=torch.as_tensor(weights, dtype=torch.float32, device=device)
    )


def _predictions(logits: torch.Tensor, is_multilabel: bool):
    if is_multilabel:
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).to(torch.int64)
    else:
        probabilities = torch.softmax(logits, dim=1)
        predictions = probabilities.argmax(dim=1)
    return predictions, probabilities


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    score = f1_score(y_true, y_pred, average="macro", zero_division=0)
    if not np.isfinite(score):
        raise ValueError("Fine-tuning produced a nonfinite macro-F1 score.")
    return float(score)


def _train_epoch(
    model, loader, optimizer, loss_fn, scaler, device, amp_enabled, clip_norm
):
    model.train()
    total_loss = 0.0
    total_samples = 0
    for pixel_values, labels, _ in loader:
        pixel_values = pixel_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(pixel_values)
            loss = loss_fn(logits, labels)
        if not torch.isfinite(loss):
            raise ValueError("Fine-tuning loss became nonfinite.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(optimizer)
        scaler.update()
        batch_size = len(labels)
        total_loss += float(loss.detach()) * batch_size
        total_samples += batch_size
    _synchronize(device)
    if total_samples != len(loader.dataset):
        raise ValueError("Training loader did not visit every expected sample exactly once.")
    return total_loss / total_samples


@torch.inference_mode()
def _evaluate(model, loader, device, amp_enabled, is_multilabel):
    model.eval()
    indices_parts = []
    labels_parts = []
    prediction_parts = []
    probability_parts = []
    for pixel_values, labels, indices in loader:
        pixel_values = pixel_values.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(pixel_values)
        predictions, probabilities = _predictions(logits, is_multilabel)
        indices_parts.append(indices.numpy())
        labels_parts.append(labels.numpy())
        prediction_parts.append(predictions.cpu().numpy())
        probability_parts.append(probabilities.float().cpu().numpy())
    _synchronize(device)
    indices = np.concatenate(indices_parts)
    labels = np.concatenate(labels_parts)
    predictions = np.concatenate(prediction_parts)
    probabilities = np.concatenate(probability_parts)
    if len(indices) != len(set(indices.tolist())) or len(indices) != len(loader.dataset):
        raise ValueError("Evaluation indices are duplicated or incomplete.")
    return indices, labels, predictions, probabilities, _macro_f1(labels, predictions)


def _release_cuda_cache() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _process_peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    multiplier = 1 if platform.system() == "Darwin" else 1024
    return int(value * multiplier)


def _tune_fold(prepared, config, processor, outer_fold, device, amp_enabled):
    train_indices, validation_indices = inner_train_validation_indices(
        prepared, outer_fold, config.evaluation_seed
    )
    trial_records = []
    for trial_number, (learning_rate, weight_decay) in enumerate(
        itertools.product(
            config.finetune.learning_rates, config.finetune.weight_decays
        )
    ):
        trial_seed = config.evaluation_seed + outer_fold * 100 + trial_number
        seed_everything(trial_seed)
        trial_start = perf_counter()
        model_load_start = perf_counter()
        model = ViTClassifier(config.model_id, len(prepared.classes)).to(device)
        _validate_model_device(model, device)
        _synchronize(device)
        model_load_seconds = perf_counter() - model_load_start
        train_loader = _loader(
            prepared,
            train_indices,
            processor,
            config.finetune.train_batch_size,
            config.finetune.num_workers,
            True,
            trial_seed,
        )
        validation_loader = _loader(
            prepared,
            validation_indices,
            processor,
            config.finetune.eval_batch_size,
            config.finetune.num_workers,
            False,
            trial_seed,
        )
        loss_fn = _loss_function(
            prepared.labels[train_indices],
            prepared.is_multilabel,
            len(prepared.classes),
            device,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        best_score = -1.0
        best_epoch = -1
        patience = 0
        epochs = []
        for epoch in range(config.finetune.max_epochs):
            epoch_start = perf_counter()
            loss = _train_epoch(
                model,
                train_loader,
                optimizer,
                loss_fn,
                scaler,
                device,
                amp_enabled,
                config.finetune.gradient_clip_norm,
            )
            _, _, _, _, score = _evaluate(
                model, validation_loader, device, amp_enabled, prepared.is_multilabel
            )
            epochs.append(
                {
                    "epoch": epoch + 1,
                    "training_loss": float(loss),
                    "validation_macro_f1": score,
                    "seconds": float(perf_counter() - epoch_start),
                }
            )
            if score > best_score + 1e-12:
                best_score = score
                best_epoch = epoch
                patience = 0
            else:
                patience += 1
                if patience >= config.finetune.early_stopping_patience:
                    break
        if best_epoch < 0:
            raise ValueError("Fine-tuning failed to select a validation epoch.")
        _synchronize(device)
        trial_records.append(
            {
                "trial": trial_number,
                "seed": trial_seed,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "best_epoch": best_epoch + 1,
                "best_validation_macro_f1": best_score,
                "model_loading_seconds": float(model_load_seconds),
                "total_seconds": float(perf_counter() - trial_start),
                "epochs": epochs,
            }
        )
        del scaler, optimizer, loss_fn, train_loader, validation_loader, model
        _release_cuda_cache()
    best = max(
        trial_records,
        key=lambda record: (
            record["best_validation_macro_f1"],
            -record["total_seconds"],
            -record["trial"],
        ),
    )
    return train_indices, validation_indices, trial_records, best


def _final_fold(prepared, config, processor, outer_fold, device, amp_enabled, best):
    train_indices = np.flatnonzero(prepared.outer_folds != outer_fold)
    test_indices = np.flatnonzero(prepared.outer_folds == outer_fold)
    if set(prepared.group_ids[train_indices]) & set(prepared.group_ids[test_indices]):
        raise ValueError("A group spans the final outer train and test sets.")
    validate_label_coverage(
        prepared.labels[train_indices],
        prepared.is_multilabel,
        "outer training split",
        len(prepared.classes),
    )
    final_seed = config.evaluation_seed + 10_000 + outer_fold
    seed_everything(final_seed)
    fit_start = perf_counter()
    model_load_start = perf_counter()
    model = ViTClassifier(config.model_id, len(prepared.classes)).to(device)
    _validate_model_device(model, device)
    _synchronize(device)
    model_load_seconds = perf_counter() - model_load_start
    train_loader = _loader(
        prepared,
        train_indices,
        processor,
        config.finetune.train_batch_size,
        config.finetune.num_workers,
        True,
        final_seed,
    )
    test_loader = _loader(
        prepared,
        test_indices,
        processor,
        config.finetune.eval_batch_size,
        config.finetune.num_workers,
        False,
        final_seed,
    )
    loss_fn = _loss_function(
        prepared.labels[train_indices],
        prepared.is_multilabel,
        len(prepared.classes),
        device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=best["learning_rate"],
        weight_decay=best["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    epoch_records = []
    training_start = perf_counter()
    for epoch in range(best["best_epoch"]):
        epoch_start = perf_counter()
        loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            scaler,
            device,
            amp_enabled,
            config.finetune.gradient_clip_norm,
        )
        epoch_records.append(
            {
                "epoch": epoch + 1,
                "training_loss": float(loss),
                "seconds": float(perf_counter() - epoch_start),
            }
        )
    _synchronize(device)
    training_seconds = perf_counter() - training_start
    evaluation_start = perf_counter()
    indices, labels, predictions, probabilities, score = _evaluate(
        model, test_loader, device, amp_enabled, prepared.is_multilabel
    )
    evaluation_seconds = perf_counter() - evaluation_start
    _synchronize(device)
    record = {
        "outer_fold": outer_fold,
        "seed": final_seed,
        "n_train": len(train_indices),
        "n_test": len(test_indices),
        "ordered_train_ids_sha256": ordered_ids_sha256(
            [prepared.sample_ids[index] for index in train_indices]
        ),
        "ordered_test_ids_sha256": ordered_ids_sha256(
            [prepared.sample_ids[index] for index in test_indices]
        ),
        "learning_rate": best["learning_rate"],
        "weight_decay": best["weight_decay"],
        "epochs": best["best_epoch"],
        "test_macro_f1": score,
        "model_loading_seconds": float(model_load_seconds),
        "training_seconds": float(training_seconds),
        "test_inference_seconds": float(evaluation_seconds),
        "total_seconds": float(perf_counter() - fit_start),
        "epoch_records": epoch_records,
    }
    del scaler, optimizer, loss_fn, train_loader, test_loader, model
    _release_cuda_cache()
    return indices, labels, predictions, probabilities, record


def _execution_metadata(device: torch.device) -> dict:
    properties = torch.cuda.get_device_properties(device)
    return {
        "framework": "torch",
        "device": str(device),
        "device_evidence": "model_parameter_device_and_cuda_memory_allocation",
        "gpu_name": properties.name,
        "gpu_total_memory_bytes": int(properties.total_memory),
        "compute_capability": f"{properties.major}.{properties.minor}",
        "visible_cuda_device_count": int(torch.cuda.device_count()),
        "torch_version": torch.__version__,
        "cuda_build_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }


def run_one(config, dataset_name: str, output_root: Path, pilot_fold: int | None) -> Path:
    end_to_end_start = perf_counter()
    provenance = build_run_provenance(config.canonical)
    scheduler = collect_condor_metadata()
    seed_everything(config.evaluation_seed)
    preparation_start = perf_counter()
    prepared = prepare_dataset(config, dataset_name)
    preparation_seconds = perf_counter() - preparation_start
    method = "finetune_pilot" if pilot_fold is not None else "finetune"
    run_dir = make_run_dir(output_root, method, dataset_name)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Fine-tuning timing requires exactly one visible CUDA GPU.")
    device = torch.device("cuda:0")
    amp_enabled = bool(config.finetune.amp)
    torch.cuda.reset_peak_memory_stats(device)

    _synchronize(device)
    method_start = perf_counter()
    processor_start = perf_counter()
    processor = AutoImageProcessor.from_pretrained(
        config.model_id,
        revision=MODEL_REVISION,
        trust_remote_code=True,
        use_fast=True,
    )
    processor_loading_seconds = perf_counter() - processor_start
    processor_config = processor.to_dict()
    folds = [pilot_fold] if pilot_fold is not None else list(range(config.outer_folds))
    tuning_records = []
    final_records = []
    n = len(prepared.sample_ids)
    assigned = np.zeros(n, dtype=np.int8)
    y_true = np.zeros_like(prepared.labels)
    y_pred = np.zeros_like(prepared.labels)
    probabilities = np.zeros((n, len(prepared.classes)), dtype=np.float32)

    for outer_fold in folds:
        inner_train, validation, trials, best = _tune_fold(
            prepared, config, processor, outer_fold, device, amp_enabled
        )
        tuning_records.append(
            {
                "outer_fold": outer_fold,
                "n_train": len(inner_train),
                "n_validation": len(validation),
                "ordered_train_ids_sha256": ordered_ids_sha256(
                    [prepared.sample_ids[index] for index in inner_train]
                ),
                "ordered_validation_ids_sha256": ordered_ids_sha256(
                    [prepared.sample_ids[index] for index in validation]
                ),
                "selected_trial": best["trial"],
                "trials": trials,
            }
        )
        if pilot_fold is not None:
            continue
        indices, labels, predictions, fold_probabilities, record = _final_fold(
            prepared, config, processor, outer_fold, device, amp_enabled, best
        )
        if np.any(assigned[indices]):
            raise ValueError("An OOF sample was assigned more than once.")
        assigned[indices] += 1
        y_true[indices] = labels
        y_pred[indices] = predictions
        probabilities[indices] = fold_probabilities
        final_records.append(record)

    _synchronize(device)
    method_seconds = perf_counter() - method_start
    complete = pilot_fold is None
    performance = None
    artifact_name = None
    if complete:
        validate_oof_coverage(prepared, assigned, y_true, probabilities)
        pooled_score = _macro_f1(y_true, y_pred)
        artifact_name = "oof_predictions.npz"
        save_npz_atomic(
            run_dir / artifact_name,
            sample_ids=np.asarray(prepared.sample_ids, dtype=str),
            group_ids=prepared.group_ids.astype(str),
            outer_folds=prepared.outer_folds,
            y_true=y_true,
            y_pred=y_pred,
            y_score=probabilities,
            classes=np.asarray(prepared.classes, dtype=str),
        )
        performance = {
            "pooled_oof_macro_f1": pooled_score,
            "fold_scores": [
                {"fold": row["outer_fold"] + 1, "f1_macro": row["test_macro_f1"]}
                for row in final_records
            ],
        }

    tuning_seconds = sum(
        trial["total_seconds"]
        for fold in tuning_records
        for trial in fold["trials"]
    )
    final_fit_seconds = sum(record["total_seconds"] for record in final_records)
    result = {
        "schema_version": SCHEMA_VERSION,
        "method": "end_to_end_vit_finetuning",
        "complete": complete,
        "pilot_outer_fold": pilot_fold,
        "config": config.canonical,
        "identity": result_identity(prepared, config),
        "manifest": prepared.manifest_info,
        "dataset_audit_fingerprints": prepared.data_audit.get("fingerprints"),
        "training_protocol": {
            "optimizer": "AdamW",
            "selection_metric": "macro_f1",
            "multiclass_loss": "class_weighted_cross_entropy",
            "multilabel_loss": "positive_weighted_binary_cross_entropy",
            "multilabel_threshold": 0.5,
            "augmentation": "none; pinned native image processor only",
            "amp_enabled": amp_enabled,
            "outer_test_used_for_selection": False,
        },
        "processor": {
            "class": type(processor).__name__,
            "config": processor_config,
            "sha256": canonical_sha256(processor_config),
        },
        "tuning": tuning_records,
        "final_folds": final_records,
        "performance": performance,
        "runtime": {
            "timer": "time.perf_counter",
            "scope": "single_process_wall_clock_with_cuda_synchronization",
            "data_preparation_seconds": float(preparation_seconds),
            "processor_loading_seconds": float(processor_loading_seconds),
            "tuning_seconds": float(tuning_seconds),
            "final_fit_and_test_seconds": float(final_fit_seconds),
            "method_total_seconds": float(method_seconds),
            "end_to_end_seconds": float(perf_counter() - end_to_end_start),
            "gpu_hours": float(method_seconds / 3600),
            "allocated_gpu_count": 1,
            "peak_memory": {
                "process_peak_rss_bytes": _process_peak_rss_bytes(),
                "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "torch_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            },
        },
        "execution": _execution_metadata(device),
        "scheduler": scheduler,
        "run_provenance": provenance,
        "artifacts": {"oof_predictions": artifact_name},
    }
    write_json_atomic(run_dir / "result.json", result)
    return run_dir


def main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)
    output_root = Path(args.output_root).resolve() if args.output_root else config.output_dir
    datasets = select_datasets(config, args.dataset)
    if args.pilot_fold is not None and len(datasets) != 1:
        raise ValueError("--pilot-fold requires exactly one --dataset.")
    for dataset_name in datasets:
        run_dir = run_one(config, dataset_name, output_root, args.pilot_fold)
        print(f"Fine-tuning result: {run_dir / 'result.json'}")


if __name__ == "__main__":
    main()
