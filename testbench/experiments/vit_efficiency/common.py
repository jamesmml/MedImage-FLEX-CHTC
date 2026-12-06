"""Shared, strictly validated data, hardware, and configuration utilities."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

from scripts.data_audit import ordered_ids_sha256
from scripts.dataset_contracts import get_dataset_contract


MODEL_ID = "google/vit-base-patch16-224-in21k"
MODEL_REVISION = "b4569560a39a0f1af58e3ddaf17facf20ab919b0"
SUPPORTED_DATASETS = ("ham10000", "chexpert")
TESTBENCH_ROOT = Path(__file__).resolve().parents[2]
JOB_ROOT = TESTBENCH_ROOT.parent

CODE_PATHS = (
    "experiments/vit_efficiency/__init__.py",
    "experiments/vit_efficiency/common.py",
    "experiments/vit_efficiency/prefetch.py",
    "experiments/vit_efficiency/run_frozen.py",
    "experiments/vit_efficiency/run_finetune.py",
    "experiments/vit_efficiency/summarize.py",
    "scripts/dataloading.py",
    "scripts/dataset_contracts.py",
    "scripts/extraction.py",
    "scripts/model_interface.py",
    "scripts/models.py",
    "scripts/oof.py",
    "scripts/provenance.py",
    "scripts/reproducibility.py",
    "scripts/runtime_metadata.py",
    "scripts/tests.py",
)

CONDOR_FIELDS = {
    "AssignedGPUs",
    "CUDACapability",
    "CUDADeviceName",
    "CUDAGlobalMemoryMb",
    "ClusterId",
    "Machine",
    "ProcId",
    "RequestCpus",
    "RequestDisk",
    "RequestGpus",
    "RequestMemory",
    "TotalSlotCpus",
    "TotalSlotMemory",
}


@dataclass(frozen=True)
class FrozenConfig:
    batch_size: int
    num_workers: int
    probe_trials: int


@dataclass(frozen=True)
class FinetuneConfig:
    train_batch_size: int
    eval_batch_size: int
    num_workers: int
    learning_rates: tuple[float, ...]
    weight_decays: tuple[float, ...]
    max_epochs: int
    early_stopping_patience: int
    gradient_clip_norm: float
    amp: bool


@dataclass(frozen=True)
class ExperimentConfig:
    model_id: str
    datasets: tuple[str, ...]
    output_dir: Path
    manifest_dir: Path
    max_samples: int
    sample_seed: int
    fold_seed: int
    evaluation_seed: int
    outer_folds: int
    chexpert_uncertainty_policy: str
    frozen: FrozenConfig
    finetune: FinetuneConfig
    canonical: dict[str, Any]
    sha256: str


@dataclass
class PreparedDataset:
    name: str
    metadata: pd.DataFrame
    image_paths: list[str]
    sample_ids: list[str]
    group_ids: np.ndarray
    labels: np.ndarray
    classes: list[str]
    is_multilabel: bool
    outer_fold_by_sample: dict[str, int]
    outer_folds: np.ndarray
    manifest_info: dict[str, Any]
    data_audit: dict[str, Any]


def _require_keys(value: dict[str, Any], expected: set[str], context: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object.")
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing or unknown:
        raise ValueError(f"{context} keys are invalid; missing={missing}, unknown={unknown}.")


def _positive_int(value: Any, context: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{context} must be a positive integer.")
    return value


def _nonnegative_int(value: Any, context: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{context} must be a nonnegative integer.")
    return value


def _finite_float(value: Any, context: str, minimum: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{context} must be numeric.")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{context} must be finite and at least {minimum}.")
    return result


def _resolve_path(value: Any, context: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a nonempty path string.")
    path = Path(value)
    return path if path.is_absolute() else JOB_ROOT / path


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def experiment_code_sha256() -> str:
    digest = hashlib.sha256()
    for relative in CODE_PATHS:
        path = TESTBENCH_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Experiment code dependency is missing: {path}")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def collect_condor_metadata() -> dict[str, Any]:
    job_ad_path = os.environ.get("_CONDOR_JOB_AD")
    result = {
        "available": False,
        "job_ad_path": job_ad_path,
        "environment": {
            key: os.environ[key]
            for key in ("CONDOR_CLUSTER_ID", "CONDOR_PROCESS_ID")
            if key in os.environ
        },
        "classad": {},
    }
    if not job_ad_path or not Path(job_ad_path).is_file():
        return result
    fields = {}
    with open(job_ad_path, "r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            name, separator, value = line.partition("=")
            name = name.strip()
            if separator and name in CONDOR_FIELDS:
                fields[name] = value.strip().strip('"')
    result["available"] = True
    result["classad"] = fields
    return result


def load_config(path: str | os.PathLike[str]) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as stream:
        raw = json.load(stream)
    top_keys = {
        "model_id", "datasets", "output_dir", "manifest_dir", "max_samples",
        "sample_seed", "fold_seed", "evaluation_seed", "outer_folds",
        "chexpert_uncertainty_policy", "frozen", "finetune",
    }
    _require_keys(raw, top_keys, "experiment config")
    if raw["model_id"] != MODEL_ID:
        raise ValueError(f"This experiment is pinned to {MODEL_ID!r}.")
    datasets = raw["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("datasets must be a nonempty JSON list.")
    if len(datasets) != len(set(datasets)):
        raise ValueError("datasets must not contain duplicates.")
    unsupported = sorted(set(datasets) - set(SUPPORTED_DATASETS))
    if unsupported:
        raise ValueError(f"Unsupported efficiency datasets: {unsupported}.")

    frozen_raw = raw["frozen"]
    _require_keys(frozen_raw, {"batch_size", "num_workers", "probe_trials"}, "frozen")
    frozen = FrozenConfig(
        batch_size=_positive_int(frozen_raw["batch_size"], "frozen.batch_size"),
        num_workers=_nonnegative_int(frozen_raw["num_workers"], "frozen.num_workers"),
        probe_trials=_positive_int(frozen_raw["probe_trials"], "frozen.probe_trials"),
    )

    finetune_raw = raw["finetune"]
    finetune_keys = {
        "train_batch_size", "eval_batch_size", "num_workers", "learning_rates",
        "weight_decays", "max_epochs", "early_stopping_patience",
        "gradient_clip_norm", "amp",
    }
    _require_keys(finetune_raw, finetune_keys, "finetune")
    learning_rates = finetune_raw["learning_rates"]
    weight_decays = finetune_raw["weight_decays"]
    if not isinstance(learning_rates, list) or not learning_rates:
        raise ValueError("finetune.learning_rates must be a nonempty list.")
    if not isinstance(weight_decays, list) or not weight_decays:
        raise ValueError("finetune.weight_decays must be a nonempty list.")
    if not isinstance(finetune_raw["amp"], bool):
        raise ValueError("finetune.amp must be boolean.")
    finetune = FinetuneConfig(
        train_batch_size=_positive_int(
            finetune_raw["train_batch_size"], "finetune.train_batch_size"
        ),
        eval_batch_size=_positive_int(
            finetune_raw["eval_batch_size"], "finetune.eval_batch_size"
        ),
        num_workers=_nonnegative_int(finetune_raw["num_workers"], "finetune.num_workers"),
        learning_rates=tuple(
            _finite_float(value, "finetune.learning_rates[]", 1e-15)
            for value in learning_rates
        ),
        weight_decays=tuple(
            _finite_float(value, "finetune.weight_decays[]", 0.0)
            for value in weight_decays
        ),
        max_epochs=_positive_int(finetune_raw["max_epochs"], "finetune.max_epochs"),
        early_stopping_patience=_positive_int(
            finetune_raw["early_stopping_patience"],
            "finetune.early_stopping_patience",
        ),
        gradient_clip_norm=_finite_float(
            finetune_raw["gradient_clip_norm"], "finetune.gradient_clip_norm", 1e-15
        ),
        amp=finetune_raw["amp"],
    )

    outer_folds = _positive_int(raw["outer_folds"], "outer_folds")
    if outer_folds != 5:
        raise ValueError("The matched manuscript comparison requires exactly five outer folds.")
    max_samples = _positive_int(raw["max_samples"], "max_samples")
    if max_samples != 5000:
        raise ValueError("The matched manuscript comparison requires max_samples=5000.")
    if raw["chexpert_uncertainty_policy"] != "finding_specific":
        raise ValueError("The primary comparator requires CheXpert finding_specific labels.")

    return ExperimentConfig(
        model_id=raw["model_id"],
        datasets=tuple(datasets),
        output_dir=_resolve_path(raw["output_dir"], "output_dir"),
        manifest_dir=_resolve_path(raw["manifest_dir"], "manifest_dir"),
        max_samples=max_samples,
        sample_seed=_nonnegative_int(raw["sample_seed"], "sample_seed"),
        fold_seed=_nonnegative_int(raw["fold_seed"], "fold_seed"),
        evaluation_seed=_nonnegative_int(raw["evaluation_seed"], "evaluation_seed"),
        outer_folds=outer_folds,
        chexpert_uncertainty_policy=raw["chexpert_uncertainty_policy"],
        frozen=frozen,
        finetune=finetune,
        canonical=raw,
        sha256=canonical_sha256(raw),
    )


def select_datasets(config: ExperimentConfig, requested: str | None) -> tuple[str, ...]:
    if requested is None:
        return config.datasets
    if requested not in config.datasets:
        raise ValueError(f"Requested dataset {requested!r} is not enabled in the config.")
    return (requested,)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def prepare_dataset(config: ExperimentConfig, dataset_name: str) -> PreparedDataset:
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}.")
    from scripts.dataloading import DATASET_MAP, load_dataset
    from scripts.reproducibility import prepare_experiment_manifest

    dataset_root = Path(DATASET_MAP[dataset_name])
    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"Expected transferred CHTC dataset directory relative to the job root: "
            f"{dataset_root.resolve()}"
        )
    contract = get_dataset_contract(dataset_name)
    source_loader, metadata = load_dataset(
        dataset_name,
        transform=None,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        chexpert_uncertainty_policy=config.chexpert_uncertainty_policy,
    )
    source_paths = [str(path) for path in source_loader.dataset.image_paths]
    source_ids = [contract.sample_id_from_path(path) for path in source_paths]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError(f"{dataset_name} source image IDs are not unique.")
    path_by_id = dict(zip(source_ids, source_paths))

    selected, fold_by_sample, manifest_info = prepare_experiment_manifest(
        metadata,
        model_id=config.model_id,
        dataset_name=dataset_name,
        id_col=contract.id_column,
        label_col=contract.label_column,
        manifest_dir=str(config.manifest_dir),
        group_col=contract.group_column,
        max_samples=config.max_samples,
        sample_seed=config.sample_seed,
        n_splits=config.outer_folds,
        fold_seed=config.fold_seed,
        available_sample_ids=source_ids,
    )
    sample_ids = selected[contract.id_column].astype(str).tolist()
    missing_paths = [sample_id for sample_id in sample_ids if sample_id not in path_by_id]
    if missing_paths:
        raise ValueError(f"Manifest samples lack image paths: {missing_paths[:5]}.")
    paths = [path_by_id[sample_id] for sample_id in sample_ids]
    groups = selected[contract.group_column].astype(str).to_numpy()
    folds = np.asarray([fold_by_sample[sample_id] for sample_id in sample_ids], dtype=int)
    if sorted(np.unique(folds).tolist()) != list(range(config.outer_folds)):
        raise ValueError("Prepared outer folds are incomplete or nonconsecutive.")
    group_fold_counts = pd.DataFrame({"group": groups, "fold": folds}).groupby("group")[
        "fold"
    ].nunique()
    if int(group_fold_counts.max()) != 1:
        raise ValueError("A patient or lesion spans multiple outer folds.")

    if contract.label_type == "multiclass":
        encoder = LabelEncoder()
        labels = encoder.fit_transform(selected[contract.label_column].astype(str))
        classes = [str(value) for value in encoder.classes_]
        is_multilabel = False
    else:
        labels = np.stack(selected[contract.label_column].to_numpy()).astype(np.int64)
        classes = list(contract.label_names)
        is_multilabel = True
        if labels.shape != (len(selected), len(classes)):
            raise ValueError("Multilabel target shape does not match the dataset contract.")
        if not set(np.unique(labels)).issubset({0, 1}):
            raise ValueError("Multilabel targets must be binary.")
    validate_label_coverage(
        labels, is_multilabel, "complete selected cohort", len(classes)
    )
    if len(selected) != config.max_samples and dataset_name == "ham10000":
        raise ValueError("HAM10000 must contain exactly 5,000 selected samples.")
    if abs(len(selected) - config.max_samples) > 10 and dataset_name == "chexpert":
        raise ValueError("CheXpert grouped selection deviates unexpectedly from 5,000 samples.")

    return PreparedDataset(
        name=dataset_name,
        metadata=selected.reset_index(drop=True),
        image_paths=paths,
        sample_ids=sample_ids,
        group_ids=groups,
        labels=np.asarray(labels),
        classes=classes,
        is_multilabel=is_multilabel,
        outer_fold_by_sample={str(key): int(value) for key, value in fold_by_sample.items()},
        outer_folds=folds,
        manifest_info=manifest_info,
        data_audit=source_loader.data_audit,
    )


def validate_label_coverage(
    labels: np.ndarray,
    is_multilabel: bool,
    context: str,
    expected_classes: int | None = None,
) -> None:
    values = np.asarray(labels)
    if values.size == 0:
        raise ValueError(f"{context} contains no labels.")
    if is_multilabel:
        if values.ndim != 2:
            raise ValueError(f"{context} multilabel targets must be a matrix.")
        invalid = [
            index for index in range(values.shape[1])
            if set(np.unique(values[:, index]).tolist()) != {0, 1}
        ]
        if invalid:
            raise ValueError(f"{context} lacks positive/negative coverage for labels {invalid}.")
    else:
        observed = set(np.unique(values).tolist()) if values.ndim == 1 else set()
        expected = set(range(expected_classes)) if expected_classes is not None else observed
        if values.ndim != 1 or len(observed) < 2 or observed != expected:
            raise ValueError(f"{context} multiclass targets lack class coverage.")


def inner_train_validation_indices(
    prepared: PreparedDataset, outer_fold: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    outer_train = np.flatnonzero(prepared.outer_folds != outer_fold)
    if not len(outer_train):
        raise ValueError("Outer training split is empty.")
    y = prepared.labels[outer_train]
    groups = prepared.group_ids[outer_train]
    signatures = (
        pd.Series(["|".join(row.astype(str)) for row in y])
        if prepared.is_multilabel
        else pd.Series(y.astype(str))
    )
    counts = signatures.value_counts()
    strata = signatures.where(signatures.map(counts) >= 5, "__rare__")
    if strata.value_counts().min() < 5:
        strata = pd.Series("__all__", index=signatures.index)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + outer_fold)
    candidates = list(splitter.split(np.empty((len(outer_train), 0)), strata, groups=groups))
    start = outer_fold % len(candidates)
    failures = []
    for offset in range(len(candidates)):
        train_local, validation_local = candidates[(start + offset) % len(candidates)]
        train_indices = outer_train[train_local]
        validation_indices = outer_train[validation_local]
        try:
            validate_split(prepared, train_indices, validation_indices, outer_fold)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        return train_indices, validation_indices
    raise ValueError(f"No valid inner split for outer fold {outer_fold}: {failures}")


def validate_split(
    prepared: PreparedDataset,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    outer_fold: int,
) -> None:
    train = np.asarray(train_indices, dtype=int)
    validation = np.asarray(validation_indices, dtype=int)
    if not len(train) or not len(validation):
        raise ValueError("Inner train/validation split is empty.")
    if set(train.tolist()) & set(validation.tolist()):
        raise ValueError("Inner train and validation indices overlap.")
    test = set(np.flatnonzero(prepared.outer_folds == outer_fold).tolist())
    if test & (set(train.tolist()) | set(validation.tolist())):
        raise ValueError("An outer-test sample entered inner model selection.")
    if set(prepared.group_ids[train]) & set(prepared.group_ids[validation]):
        raise ValueError("A group spans inner train and validation sets.")
    validate_label_coverage(
        prepared.labels[train], prepared.is_multilabel, "inner train", len(prepared.classes)
    )
    validate_label_coverage(
        prepared.labels[validation],
        prepared.is_multilabel,
        "inner validation",
        len(prepared.classes),
    )


def validate_oof_coverage(
    prepared: PreparedDataset, assigned: np.ndarray, y_true: np.ndarray, probabilities: np.ndarray
) -> None:
    assigned = np.asarray(assigned)
    if assigned.shape != (len(prepared.sample_ids),) or not np.all(assigned == 1):
        raise ValueError("Every selected sample must receive exactly one outer-test prediction.")
    if not np.array_equal(np.asarray(y_true), prepared.labels):
        raise ValueError("OOF targets do not exactly match the prepared cohort.")
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(prepared.sample_ids), len(prepared.classes)):
        raise ValueError("OOF probability shape is invalid.")
    if not np.isfinite(probabilities).all():
        raise ValueError("OOF probabilities contain nonfinite values.")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("OOF probabilities must lie in [0, 1].")


def result_identity(prepared: PreparedDataset, config: ExperimentConfig) -> dict[str, Any]:
    return {
        "model_id": config.model_id,
        "model_revision": MODEL_REVISION,
        "dataset": prepared.name,
        "config_sha256": config.sha256,
        "experiment_code_sha256": experiment_code_sha256(),
        "manifest_sha256": prepared.manifest_info["sha256"],
        "ordered_sample_ids_sha256": ordered_ids_sha256(prepared.sample_ids),
        "n_samples": len(prepared.sample_ids),
        "n_groups": int(len(np.unique(prepared.group_ids))),
        "outer_folds": config.outer_folds,
        "classes": prepared.classes,
        "label_type": "multilabel" if prepared.is_multilabel else "multiclass",
    }


def make_run_dir(root: Path, method: str, dataset: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = root / f"{method}_{dataset}_{timestamp}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(temporary, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def save_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp-{os.getpid()}.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
