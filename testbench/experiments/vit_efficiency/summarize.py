"""Validate a matched CHTC pair and calculate cumulative-compute break-even."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

from experiments.vit_efficiency import SCHEMA_VERSION
from experiments.vit_efficiency.common import write_json_atomic


IDENTITY_FIELDS = (
    "model_id",
    "model_revision",
    "dataset",
    "config_sha256",
    "experiment_code_sha256",
    "manifest_sha256",
    "ordered_sample_ids_sha256",
    "n_samples",
    "n_groups",
    "outer_folds",
    "classes",
    "label_type",
)
PACKAGE_FIELDS = ("torch", "transformers", "numpy", "scikit_learn", "pillow")


def _read_result(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as stream:
        result = json.load(stream)
    if result.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported result schema in {path}.")
    return result


def _job_identity(result: dict[str, Any]) -> tuple[str, str] | None:
    scheduler = result.get("scheduler", {})
    classad = scheduler.get("classad", {})
    environment = scheduler.get("environment", {})
    cluster = classad.get("ClusterId") or environment.get("CONDOR_CLUSTER_ID")
    process = classad.get("ProcId") or environment.get("CONDOR_PROCESS_ID")
    if cluster is None and process is None:
        return None
    if cluster is None or process is None:
        raise ValueError("Incomplete Condor job identity in a result.")
    return str(cluster), str(process)


def _gpu_signature(result: dict[str, Any]) -> list[tuple[Any, Any]]:
    devices = (
        result.get("run_provenance", {})
        .get("hardware", {})
        .get("accelerators", {})
        .get("gpus", [])
    )
    return [(device.get("name"), device.get("memory_bytes")) for device in devices]


def validate_pair(frozen: dict[str, Any], finetune: dict[str, Any]) -> None:
    if frozen.get("method") != "frozen_embedding_logistic_probe":
        raise ValueError("The frozen result has the wrong method.")
    if finetune.get("method") != "end_to_end_vit_finetuning":
        raise ValueError("The fine-tuning result has the wrong method.")
    if finetune.get("complete") is not True:
        raise ValueError("Pilot or incomplete fine-tuning results cannot be summarized.")
    for field in IDENTITY_FIELDS:
        if frozen.get("identity", {}).get(field) != finetune.get("identity", {}).get(field):
            raise ValueError(f"Frozen and fine-tuning identity mismatch: {field}.")
    outer_folds = frozen["identity"]["outer_folds"]
    final_folds = finetune.get("final_folds", [])
    if sorted(record.get("outer_fold") for record in final_folds) != list(
        range(outer_folds)
    ):
        raise ValueError("Fine-tuning result does not contain each outer fold exactly once.")
    if frozen.get("performance") is None or finetune.get("performance") is None:
        raise ValueError("Both methods must contain final OOF performance.")
    if frozen.get("dataset_audit_fingerprints") != finetune.get(
        "dataset_audit_fingerprints"
    ):
        raise ValueError("Frozen and fine-tuning dataset fingerprints differ.")

    frozen_job = _job_identity(frozen)
    finetune_job = _job_identity(finetune)
    if frozen_job is not None or finetune_job is not None:
        if frozen_job != finetune_job:
            raise ValueError("Frozen and fine-tuning results came from different Condor jobs.")

    frozen_gpus = _gpu_signature(frozen)
    finetune_gpus = _gpu_signature(finetune)
    if not frozen_gpus or frozen_gpus != finetune_gpus:
        raise ValueError("Frozen and fine-tuning runs require the same visible GPU profile.")
    if len(frozen_gpus) != 1:
        raise ValueError("The comparison requires exactly one visible GPU.")

    frozen_packages = frozen.get("run_provenance", {}).get("runtime", {}).get(
        "package_versions", {}
    )
    finetune_packages = finetune.get("run_provenance", {}).get("runtime", {}).get(
        "package_versions", {}
    )
    for package in PACKAGE_FIELDS:
        if not frozen_packages.get(package) or frozen_packages.get(
            package
        ) != finetune_packages.get(package):
            raise ValueError(f"Frozen and fine-tuning package mismatch: {package}.")


def first_break_even(one_time: float, probe: float, finetune: float) -> int | None:
    if any(not math.isfinite(value) or value < 0 for value in (one_time, probe, finetune)):
        raise ValueError("Runtime inputs must be finite and nonnegative.")
    if finetune <= probe:
        return None
    estimate = max(1, math.ceil(one_time / (finetune - probe)))
    while one_time + estimate * probe > estimate * finetune:
        estimate += 1
    return estimate


def build_summary(
    frozen: dict[str, Any], finetune: dict[str, Any], max_repeats: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    validate_pair(frozen, finetune)
    if not isinstance(max_repeats, int) or isinstance(max_repeats, bool) or max_repeats < 1:
        raise ValueError("max_repeats must be a positive integer.")
    frozen_runtime = frozen["runtime"]
    finetune_runtime = finetune["runtime"]
    one_time = float(
        frozen_runtime["model_loading_seconds"] + frozen_runtime["extraction_seconds"]
    )
    probe = float(frozen_runtime["probe_seconds"])
    full_finetune = float(finetune_runtime["method_total_seconds"])
    break_even = first_break_even(one_time, probe, full_finetune)
    rows = []
    for repeats in range(1, max_repeats + 1):
        frozen_seconds = one_time + repeats * probe
        finetune_seconds = repeats * full_finetune
        saved_seconds = finetune_seconds - frozen_seconds
        rows.append(
            {
                "dataset": frozen["identity"]["dataset"],
                "repeated_analyses": repeats,
                "frozen_cumulative_seconds": frozen_seconds,
                "finetune_cumulative_seconds": finetune_seconds,
                "seconds_saved_by_frozen": saved_seconds,
                "percent_saved_by_frozen": (
                    100.0 * saved_seconds / finetune_seconds if finetune_seconds else 0.0
                ),
            }
        )
    summary = {
        "schema_version": SCHEMA_VERSION,
        "identity": frozen["identity"],
        "matched_condor_job": _job_identity(frozen),
        "gpu_profile": _gpu_signature(frozen),
        "cost_definition": {
            "frozen_one_time_seconds": one_time,
            "frozen_per_analysis_probe_seconds": probe,
            "finetune_per_analysis_seconds": full_finetune,
            "fine_tuning_cost_includes": (
                "training-only hyperparameter selection plus five final outer-fold fits"
            ),
            "excluded_from_both_methods": "dataset preparation and untimed checkpoint prefetch",
        },
        "break_even_repeated_analyses": break_even,
        "performance": {
            "frozen_pooled_oof_macro_f1": frozen["performance"][
                "pooled_oof_macro_f1"
            ],
            "finetune_pooled_oof_macro_f1": finetune["performance"][
                "pooled_oof_macro_f1"
            ],
            "finetune_minus_frozen_macro_f1": (
                finetune["performance"]["pooled_oof_macro_f1"]
                - frozen["performance"]["pooled_oof_macro_f1"]
            ),
        },
        "max_repeats_reported": max_repeats,
    }
    return summary, rows


def _write_csv_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(temporary, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--finetune", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-repeats", type=int, default=10)
    args = parser.parse_args()
    frozen = _read_result(args.frozen)
    finetune = _read_result(args.finetune)
    summary, rows = build_summary(frozen, finetune, args.max_repeats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output_dir / "efficiency_summary.json", summary)
    _write_csv_atomic(args.output_dir / "cumulative_compute.csv", rows)
    print(f"Summary: {args.output_dir / 'efficiency_summary.json'}")


if __name__ == "__main__":
    main()
