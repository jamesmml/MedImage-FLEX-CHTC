"""Time cohort-only ViT extraction plus the existing nested logistic probe."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from torch.utils.data import DataLoader

from experiments.vit_efficiency import SCHEMA_VERSION
from experiments.vit_efficiency.common import (
    MODEL_REVISION,
    collect_condor_metadata,
    load_config,
    make_run_dir,
    prepare_dataset,
    result_identity,
    save_npz_atomic,
    seed_everything,
    select_datasets,
    write_json_atomic,
)
from scripts.dataloading import GeneralDataset, custom_collate_function
from scripts.dataset_contracts import get_dataset_contract
from scripts.extraction import extract_embeddings, preprocessing_fingerprint
from scripts.models import build_backend
from scripts.oof import validate_oof_artifact
from scripts.provenance import build_run_provenance
from scripts.runtime_metadata import (
    collect_backend_execution_metadata,
    collect_peak_memory,
    reset_peak_memory,
    synchronize_backend,
)
from scripts.tests import logistic_regression_cv


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run matched cohort-only frozen ViT timing and nested probing."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", choices=("ham10000", "chexpert"))
    parser.add_argument("--output-root")
    return parser


def _validate_artifact(artifact: dict, prepared) -> None:
    validate_oof_artifact(artifact)
    sample_ids = np.asarray(artifact["sample_ids"]).astype(str).tolist()
    if sample_ids != prepared.sample_ids:
        raise ValueError("Frozen OOF sample order does not match the selected manifest.")
    if not np.array_equal(np.asarray(artifact["outer_folds"]), prepared.outer_folds):
        raise ValueError("Frozen OOF folds do not match the selected manifest.")


def run_one(config, dataset_name: str, output_root: Path) -> Path:
    end_to_end_start = perf_counter()
    provenance = build_run_provenance(config.canonical)
    scheduler = collect_condor_metadata()
    seed_everything(config.evaluation_seed)
    preparation_start = perf_counter()
    prepared = prepare_dataset(config, dataset_name)
    preparation_seconds = perf_counter() - preparation_start
    contract = get_dataset_contract(dataset_name)
    run_dir = make_run_dir(output_root, "frozen", dataset_name)

    model_loading_start = perf_counter()
    backend = build_backend(config.model_id)
    synchronize_backend(backend)
    model_loading_seconds = perf_counter() - model_loading_start
    reset_peak_memory(backend)
    backend_revision = backend.preprocessing_spec.get("weights", {}).get("revision")
    if backend_revision != MODEL_REVISION:
        raise ValueError("Frozen backend revision differs from the pinned experiment revision.")
    if not str(getattr(backend, "device", "")).startswith("cuda"):
        raise RuntimeError("Frozen timing requires a CUDA backend on CHTC.")

    dataset = GeneralDataset(prepared.metadata, prepared.image_paths, backend.get_transform())
    loader = DataLoader(
        dataset,
        batch_size=config.frozen.batch_size,
        shuffle=False,
        collate_fn=custom_collate_function,
        num_workers=config.frozen.num_workers,
        persistent_workers=config.frozen.num_workers > 0,
    )
    loader.dataset_name = dataset_name
    loader.data_audit = prepared.data_audit
    embeddings, paths, source, extraction_runtime = extract_embeddings(
        loader,
        backend,
        normalize=True,
        cache=False,
        return_runtime=True,
    )
    if source != "computed":
        raise ValueError("Frozen timing must use fresh computation, not an embedding cache.")
    if [str(path) for path in paths] != prepared.image_paths:
        raise ValueError("Extracted image order differs from the selected cohort order.")
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.shape != (len(prepared.sample_ids), 768):
        raise ValueError(f"Expected a [n, 768] ViT embedding matrix; found {embeddings.shape}.")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, rtol=1e-4, atol=1e-5):
        raise ValueError("Frozen embeddings are not unit normalized.")

    probe_start = perf_counter()
    probe_summary, artifact = logistic_regression_cv(
        dataset_name,
        embeddings,
        prepared.metadata,
        prepared.image_paths,
        id_col=contract.id_column,
        label_col=contract.label_column,
        n_splits=config.outer_folds,
        random_state=config.evaluation_seed,
        n_trials=config.frozen.probe_trials,
        outer_folds=prepared.outer_fold_by_sample,
        group_col=contract.group_column,
        sample_ids=prepared.sample_ids,
        return_oof=True,
    )
    probe_seconds = perf_counter() - probe_start
    _validate_artifact(artifact, prepared)
    memory = collect_peak_memory(backend)
    execution = collect_backend_execution_metadata(backend)
    if execution.get("observed_device") not in {"cuda", "cuda:0"}:
        raise RuntimeError(f"Frozen execution was not observed on CUDA: {execution}")
    visible_devices = (execution.get("torch") or {}).get("visible_cuda_devices", [])
    if len(visible_devices) != 1:
        raise RuntimeError("Frozen timing requires exactly one visible CUDA GPU.")

    artifact_path = run_dir / "oof_predictions.npz"
    save_npz_atomic(artifact_path, **artifact)
    method_seconds = model_loading_seconds + extraction_runtime["total_seconds"] + probe_seconds
    result = {
        "schema_version": SCHEMA_VERSION,
        "method": "frozen_embedding_logistic_probe",
        "config": config.canonical,
        "identity": result_identity(prepared, config),
        "manifest": prepared.manifest_info,
        "dataset_audit_fingerprints": prepared.data_audit.get("fingerprints"),
        "preprocessing": backend.preprocessing_spec,
        "preprocessing_sha256": preprocessing_fingerprint(backend),
        "performance": {
            "pooled_oof_macro_f1": float(probe_summary["pooled_oof_f1_macro"]),
            "fold_scores": probe_summary["fold_scores"],
            "best_params_by_fold": probe_summary["best_params_by_fold"],
        },
        "runtime": {
            "timer": "time.perf_counter",
            "scope": "single_process_wall_clock_with_cuda_synchronization",
            "data_preparation_seconds": float(preparation_seconds),
            "model_loading_seconds": float(model_loading_seconds),
            "extraction_seconds": float(extraction_runtime["total_seconds"]),
            "extraction_compute_seconds": float(extraction_runtime["compute_seconds"]),
            "probe_seconds": float(probe_seconds),
            "method_total_seconds": float(method_seconds),
            "end_to_end_seconds": float(perf_counter() - end_to_end_start),
            "gpu_hours": float(method_seconds / 3600),
            "allocated_gpu_count": 1,
            "peak_memory": memory,
        },
        "execution": execution,
        "scheduler": scheduler,
        "run_provenance": provenance,
        "artifacts": {"oof_predictions": artifact_path.name},
    }
    write_json_atomic(run_dir / "result.json", result)
    return run_dir


def main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)
    output_root = Path(args.output_root).resolve() if args.output_root else config.output_dir
    for dataset_name in select_datasets(config, args.dataset):
        run_dir = run_one(config, dataset_name, output_root)
        print(f"Frozen result: {run_dir / 'result.json'}")


if __name__ == "__main__":
    main()
