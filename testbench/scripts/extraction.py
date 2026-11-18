"""
extraction.py

This file contains the logic for extracting embeddings from a dataset.
"""

import os
from time import perf_counter
import numpy as np
from tqdm import tqdm

from scripts.data_audit import ordered_ids_sha256
from scripts.dataset_contracts import get_dataset_contract
from scripts.provenance import canonical_json_sha256

CACHE_SCHEMA_VERSION = 2
PROHIBITED_CHARS = ["\\", "/", ":", "*", "?", "\"", "<", ">", "|"]
PREPROCESSING_SPEC_FIELDS = {
    "schema_version",
    "model_id",
    "framework",
    "weights",
    "input",
    "embedding_output",
}

def _clean_filename(filename, desired_char):
        """
        Helper function for standardizing embedding filenames.

        Args:
            filename : Initial file basename
            desired_char : Replacement for illegal characters

        Returns:
            filename : Cleaned, legal file basename
        """
        for char in PROHIBITED_CHARS:
            filename = filename.replace(char, desired_char)
        return filename

def preprocessing_fingerprint(backend):
    spec = getattr(backend, "preprocessing_spec", None)
    if not isinstance(spec, dict):
        raise ValueError("Embedding backend is missing its preprocessing contract.")
    missing = sorted(PREPROCESSING_SPEC_FIELDS - set(spec))
    if missing:
        raise ValueError(f"Preprocessing contract is missing fields: {missing}")
    if str(spec["model_id"]) != str(backend.model_id):
        raise ValueError("Preprocessing contract model ID does not match the backend.")
    return canonical_json_sha256(spec)


def _cache_paths(dataloader, backend, normalize):
    preprocessing_sha256 = preprocessing_fingerprint(backend)
    cohort_ids = _sample_ids(
        dataloader.dataset_name, list(dataloader.dataset.image_paths)
    )
    _require_unique_sample_ids(cohort_ids, "Cache cohort")
    cohort_sha256 = ordered_ids_sha256(cohort_ids)
    legacy_filename = (
        f"{backend.model_id}+{dataloader.dataset_name}+"
        f"pre-{preprocessing_sha256[:12]}"
    )
    legacy_filename = _clean_filename(legacy_filename, "-").replace(".", "")
    filename = f"{legacy_filename}+cohort-{cohort_sha256[:12]}"
    filename = _clean_filename(filename, "-").replace(".", "")
    normalization = "normalized" if normalize else "unnormalized"
    base_path = f".{os.sep}embeddings{os.sep}{filename}-{normalization}"
    legacy_base = f".{os.sep}embeddings{os.sep}{legacy_filename}"
    return f"{base_path}.npz", f"{legacy_base}.npy"


def _precohort_cache_path(dataloader, backend, normalize):
    preprocessing_sha256 = preprocessing_fingerprint(backend)
    filename = (
        f"{backend.model_id}+{dataloader.dataset_name}+"
        f"pre-{preprocessing_sha256[:12]}"
    )
    filename = _clean_filename(filename, "-").replace(".", "")
    normalization = "normalized" if normalize else "unnormalized"
    return f".{os.sep}embeddings{os.sep}{filename}-{normalization}.npz"


def _sample_ids(dataset_name, image_paths):
    contract = get_dataset_contract(dataset_name)
    return [contract.sample_id_from_path(path) for path in image_paths]


def _require_unique_sample_ids(sample_ids, context):
    if len(set(sample_ids)) != len(sample_ids):
        seen = set()
        duplicates = []
        for sample_id in sample_ids:
            if sample_id in seen and sample_id not in duplicates:
                duplicates.append(sample_id)
            seen.add(sample_id)
        raise ValueError(f"{context} contains duplicate sample IDs: {duplicates[:5]}")


def _validate_embedding_array(embeddings, sample_ids, context):
    if embeddings.ndim != 2:
        raise ValueError(f"{context} embeddings must be a two-dimensional array.")
    if embeddings.shape[0] != len(sample_ids):
        raise ValueError(
            f"{context} embedding rows ({embeddings.shape[0]}) do not match "
            f"sample IDs ({len(sample_ids)})."
        )
    _require_unique_sample_ids(sample_ids, context)


def _write_embedding_cache(
    filepath,
    embeddings,
    sample_ids,
    dataset_name,
    model_id,
    preprocessing_sha256,
    normalize,
):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    temporary_path = f"{filepath}.tmp-{os.getpid()}.npz"
    try:
        np.savez(
            temporary_path,
            schema_version=np.asarray(CACHE_SCHEMA_VERSION, dtype=np.int64),
            dataset_name=np.asarray(str(dataset_name)),
            model_id=np.asarray(str(model_id)),
            preprocessing_sha256=np.asarray(str(preprocessing_sha256)),
            normalized=np.asarray(bool(normalize)),
            sample_ids=np.asarray(sample_ids, dtype=str),
            ordered_ids_sha256=np.asarray(ordered_ids_sha256(sample_ids)),
            embeddings=embeddings,
        )
        os.replace(temporary_path, filepath)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _load_embedding_cache(filepath, dataloader, backend, normalize):
    required_fields = {
        "schema_version",
        "dataset_name",
        "model_id",
        "preprocessing_sha256",
        "normalized",
        "sample_ids",
        "ordered_ids_sha256",
        "embeddings",
    }
    try:
        with np.load(filepath, allow_pickle=False) as cache_file:
            missing_fields = sorted(required_fields - set(cache_file.files))
            if missing_fields:
                raise ValueError(f"missing fields: {missing_fields}")

            schema_version = int(cache_file["schema_version"].item())
            dataset_name = str(cache_file["dataset_name"].item())
            model_id = str(cache_file["model_id"].item())
            cached_preprocessing_sha256 = str(
                cache_file["preprocessing_sha256"].item()
            )
            cached_normalize = bool(cache_file["normalized"].item())
            cached_sample_ids = cache_file["sample_ids"].astype(str).tolist()
            cached_hash = str(cache_file["ordered_ids_sha256"].item())
            embeddings = np.asarray(cache_file["embeddings"])
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"Invalid embedding cache at {filepath}: {exc}") from exc

    if schema_version != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"Embedding cache schema mismatch at {filepath}: "
            f"expected {CACHE_SCHEMA_VERSION}, found {schema_version}."
        )
    if dataset_name != dataloader.dataset_name:
        raise ValueError(
            f"Embedding cache dataset mismatch at {filepath}: "
            f"expected {dataloader.dataset_name}, found {dataset_name}."
        )
    if model_id != str(backend.model_id):
        raise ValueError(
            f"Embedding cache model mismatch at {filepath}: "
            f"expected {backend.model_id}, found {model_id}."
        )
    current_preprocessing_sha256 = preprocessing_fingerprint(backend)
    if cached_preprocessing_sha256 != current_preprocessing_sha256:
        raise ValueError(
            f"Embedding cache preprocessing mismatch at {filepath}."
        )
    if cached_normalize != bool(normalize):
        raise ValueError(f"Embedding cache normalization mismatch at {filepath}.")

    _validate_embedding_array(embeddings, cached_sample_ids, "Embedding cache")
    if cached_hash != ordered_ids_sha256(cached_sample_ids):
        raise ValueError(f"Embedding cache sample-ID hash mismatch at {filepath}.")

    current_paths = list(dataloader.dataset.image_paths)
    current_sample_ids = _sample_ids(dataloader.dataset_name, current_paths)
    _require_unique_sample_ids(current_sample_ids, "Current dataset")
    cached_set = set(cached_sample_ids)
    current_set = set(current_sample_ids)
    if cached_set != current_set:
        missing = sorted(cached_set - current_set)
        added = sorted(current_set - cached_set)
        raise ValueError(
            f"Embedding cache sample IDs do not match the current dataset at {filepath}; "
            f"missing from current dataset: {missing[:5]}; "
            f"new in current dataset: {added[:5]}."
        )

    path_by_sample_id = dict(zip(current_sample_ids, current_paths))
    aligned_paths = [path_by_sample_id[sample_id] for sample_id in cached_sample_ids]
    return embeddings, aligned_paths

def extract_embeddings(dataloader, backend, normalize=True, cache=False,
                       return_runtime=False):
    """
    Extracts the embeddings for a given model from a given dataset.

    Args:
        dataloader : DataLoader object used to load image batches
        backend : EmbeddingBackend object used to reference a model
        normalize : If True, embeddings are normalized
        cache : If True, embeddings are stored locally to prevent future recomputation
        return_metadata : If True, include embedding source metadata
    
    Returns:
        all_embs : A list of all embeddings - one per image
        all_paths : A list of all local, absolute image paths
        source : Whether embeddings were computed or loaded from cache

    """
    total_start = perf_counter()
    filepath, legacy_filepath = _cache_paths(dataloader, backend, normalize)
    precohort_filepath = _precohort_cache_path(dataloader, backend, normalize)
    preprocessing_sha256 = preprocessing_fingerprint(backend)

    if cache and os.path.exists(filepath):
        print(f"Embeddings cache detected! Loading '{os.path.abspath(filepath)}'")
        cache_read_start = perf_counter()
        embeddings, image_paths = _load_embedding_cache(
            filepath, dataloader, backend, normalize
        )
        cache_read_seconds = perf_counter() - cache_read_start
        runtime = {
            "total_seconds": float(perf_counter() - total_start),
            "compute_seconds": 0.0,
            "cache_read_seconds": float(cache_read_seconds),
            "cache_write_seconds": 0.0,
        }
        result = (embeddings, image_paths, "cache")
        return (*result, runtime) if return_runtime else result

    if cache and os.path.exists(precohort_filepath):
        print(
            "Validated pre-cohort embedding cache detected! "
            f"Loading '{os.path.abspath(precohort_filepath)}'"
        )
        cache_read_start = perf_counter()
        embeddings, image_paths = _load_embedding_cache(
            precohort_filepath, dataloader, backend, normalize
        )
        cache_read_seconds = perf_counter() - cache_read_start
        sample_ids = _sample_ids(dataloader.dataset_name, image_paths)
        cache_write_start = perf_counter()
        _write_embedding_cache(
            filepath,
            embeddings,
            sample_ids,
            dataloader.dataset_name,
            backend.model_id,
            preprocessing_sha256,
            normalize,
        )
        cache_write_seconds = perf_counter() - cache_write_start
        print(f"Embedding cache migrated to: {os.path.abspath(filepath)}\n")
        runtime = {
            "total_seconds": float(perf_counter() - total_start),
            "compute_seconds": 0.0,
            "cache_read_seconds": float(cache_read_seconds),
            "cache_write_seconds": float(cache_write_seconds),
        }
        result = (embeddings, image_paths, "cache")
        return (*result, runtime) if return_runtime else result

    if cache and os.path.exists(legacy_filepath):
        print(
            f"Ignoring legacy matrix-only cache '{os.path.abspath(legacy_filepath)}'; "
            "it cannot prove image-row alignment."
        )

    from scripts.runtime_metadata import synchronize_backend
    synchronize_backend(backend)
    compute_start = perf_counter()
    embedding_batches = []
    image_paths = []
    for batch in tqdm(dataloader, desc="Extracting embeddings"):
        images, paths = batch
        embeddings = backend.encode_batch(images)

        if not hasattr(backend, "observed_output_device"):
            output_device = getattr(embeddings, "device", None)
            backend.observed_output_device = (
                str(output_device) if output_device is not None else "unknown"
            )

        if normalize:
            embeddings = embeddings / embeddings.norm(p=2, dim=-1, keepdim=True)

        batch_embeddings = embeddings.cpu().numpy()
        if batch_embeddings.ndim != 2 or batch_embeddings.shape[0] != len(paths):
            raise ValueError(
                "Embedding batch rows do not match the batch image paths."
            )
        embedding_batches.append(batch_embeddings)
        image_paths.extend(paths)

    if not embedding_batches:
        raise ValueError("Embedding extraction produced no batches.")
    embeddings = np.concatenate(embedding_batches, axis=0)
    sample_ids = _sample_ids(dataloader.dataset_name, image_paths)
    _validate_embedding_array(embeddings, sample_ids, "Extracted embeddings")

    current_sample_ids = _sample_ids(
        dataloader.dataset_name, dataloader.dataset.image_paths
    )
    _require_unique_sample_ids(current_sample_ids, "Current dataset")
    if set(sample_ids) != set(current_sample_ids):
        raise ValueError(
            "Extracted sample IDs do not match the dataset sample IDs."
        )
    synchronize_backend(backend)
    compute_seconds = perf_counter() - compute_start

    cache_write_seconds = 0.0
    if cache:
        cache_write_start = perf_counter()
        _write_embedding_cache(
            filepath,
            embeddings,
            sample_ids,
            dataloader.dataset_name,
            backend.model_id,
            preprocessing_sha256,
            normalize,
        )
        cache_write_seconds = perf_counter() - cache_write_start
        print(f"Embeddings cached to: {os.path.abspath(filepath)}\n")

    runtime = {
        "total_seconds": float(perf_counter() - total_start),
        "compute_seconds": float(compute_seconds),
        "cache_read_seconds": 0.0,
        "cache_write_seconds": float(cache_write_seconds),
    }
    result = (embeddings, image_paths, "computed")
    return (*result, runtime) if return_runtime else result
