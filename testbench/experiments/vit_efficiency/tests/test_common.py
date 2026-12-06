import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.vit_efficiency.common import (
    MODEL_ID,
    PreparedDataset,
    collect_condor_metadata,
    inner_train_validation_indices,
    load_config,
    validate_oof_coverage,
)
from experiments.vit_efficiency.summarize import build_summary, first_break_even


def _prepared_multiclass():
    groups = np.repeat(np.arange(75), 2).astype(str)
    folds = np.repeat(np.arange(75) % 5, 2)
    labels = np.repeat(np.arange(75) % 3, 2)
    sample_ids = [f"sample-{index}" for index in range(len(groups))]
    return PreparedDataset(
        name="ham10000",
        metadata=pd.DataFrame(),
        image_paths=[f"/{sample_id}.jpg" for sample_id in sample_ids],
        sample_ids=sample_ids,
        group_ids=groups,
        labels=labels,
        classes=["a", "b", "c"],
        is_multilabel=False,
        outer_fold_by_sample=dict(zip(sample_ids, folds)),
        outer_folds=folds,
        manifest_info={"sha256": "a" * 64},
        data_audit={},
    )


def _identity():
    return {
        "model_id": MODEL_ID,
        "model_revision": "b" * 40,
        "dataset": "ham10000",
        "config_sha256": "c" * 64,
        "experiment_code_sha256": "9" * 64,
        "manifest_sha256": "d" * 64,
        "ordered_sample_ids_sha256": "e" * 64,
        "n_samples": 5000,
        "n_groups": 3717,
        "outer_folds": 5,
        "classes": ["a", "b"],
        "label_type": "multiclass",
    }


def _paired_results():
    provenance = {
        "hardware": {
            "accelerators": {
                "gpus": [{"name": "NVIDIA L40S", "memory_bytes": 48_000_000_000}]
            }
        },
        "runtime": {
            "package_versions": {
                "torch": "2.5.1",
                "transformers": "4.57.1",
                "numpy": "2.0.0",
                "scikit_learn": "1.7.2",
                "pillow": "11.3.0",
            }
        },
    }
    scheduler = {
        "available": True,
        "classad": {"ClusterId": "123", "ProcId": "0"},
        "environment": {},
    }
    frozen = {
        "schema_version": 1,
        "method": "frozen_embedding_logistic_probe",
        "identity": _identity(),
        "dataset_audit_fingerprints": {"metadata": "a"},
        "performance": {"pooled_oof_macro_f1": 0.6},
        "runtime": {
            "model_loading_seconds": 10.0,
            "extraction_seconds": 20.0,
            "probe_seconds": 5.0,
        },
        "scheduler": copy.deepcopy(scheduler),
        "run_provenance": copy.deepcopy(provenance),
    }
    finetune = {
        "schema_version": 1,
        "method": "end_to_end_vit_finetuning",
        "complete": True,
        "identity": _identity(),
        "dataset_audit_fingerprints": {"metadata": "a"},
        "final_folds": [{"outer_fold": index} for index in range(5)],
        "performance": {"pooled_oof_macro_f1": 0.7},
        "runtime": {"method_total_seconds": 20.0},
        "scheduler": copy.deepcopy(scheduler),
        "run_provenance": copy.deepcopy(provenance),
    }
    return frozen, finetune


class EfficiencyExperimentTests(unittest.TestCase):
    def test_example_config_is_strict_and_valid(self):
        source = {
            "model_id": MODEL_ID,
            "datasets": ["ham10000", "chexpert"],
            "output_dir": "vit_efficiency_results",
            "manifest_dir": "vit_efficiency_manifests",
            "max_samples": 5000,
            "sample_seed": 42,
            "fold_seed": 42,
            "evaluation_seed": 42,
            "outer_folds": 5,
            "chexpert_uncertainty_policy": "finding_specific",
            "frozen": {"batch_size": 32, "num_workers": 0, "probe_trials": 15},
            "finetune": {
                "train_batch_size": 16,
                "eval_batch_size": 32,
                "num_workers": 0,
                "learning_rates": [1e-5],
                "weight_decays": [0.0],
                "max_epochs": 2,
                "early_stopping_patience": 1,
                "gradient_clip_norm": 1.0,
                "amp": True,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            self.assertEqual(load_config(path).outer_folds, 5)
            invalid = copy.deepcopy(source)
            invalid["outer_folds"] = 4
            path.write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly five"):
                load_config(path)

    def test_inner_split_is_group_isolated_and_excludes_outer_test(self):
        prepared = _prepared_multiclass()
        train, validation = inner_train_validation_indices(prepared, outer_fold=2, seed=42)
        self.assertFalse(set(train) & set(validation))
        self.assertFalse(set(prepared.group_ids[train]) & set(prepared.group_ids[validation]))
        test = set(np.flatnonzero(prepared.outer_folds == 2))
        self.assertFalse(test.intersection(set(train) | set(validation)))
        self.assertEqual(set(prepared.labels[train]), {0, 1, 2})
        self.assertEqual(set(prepared.labels[validation]), {0, 1, 2})

    def test_oof_validation_requires_exactly_one_prediction(self):
        prepared = _prepared_multiclass()
        assigned = np.ones(len(prepared.sample_ids), dtype=int)
        probabilities = np.full((len(prepared.sample_ids), 3), 1 / 3)
        validate_oof_coverage(prepared, assigned, prepared.labels, probabilities)
        assigned[0] = 2
        with self.assertRaisesRegex(ValueError, "exactly one"):
            validate_oof_coverage(prepared, assigned, prepared.labels, probabilities)

    def test_break_even_and_pair_validation(self):
        self.assertEqual(first_break_even(30.0, 5.0, 20.0), 2)
        frozen, finetune = _paired_results()
        summary, rows = build_summary(frozen, finetune, 4)
        self.assertEqual(summary["break_even_repeated_analyses"], 2)
        self.assertEqual(rows[1]["seconds_saved_by_frozen"], 0.0)
        mismatched = copy.deepcopy(finetune)
        mismatched["scheduler"]["classad"]["ProcId"] = "1"
        with self.assertRaisesRegex(ValueError, "different Condor jobs"):
            build_summary(frozen, mismatched, 4)

    def test_pilot_result_is_rejected(self):
        frozen, finetune = _paired_results()
        finetune["complete"] = False
        with self.assertRaisesRegex(ValueError, "Pilot or incomplete"):
            build_summary(frozen, finetune, 4)

    def test_condor_metadata_only_captures_whitelisted_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            job_ad = Path(directory) / "job.ad"
            job_ad.write_text(
                'ClusterId = 123\nProcId = 4\nMachine = "gpu.example"\nOwner = "private"\n',
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"_CONDOR_JOB_AD": str(job_ad), "CONDOR_CLUSTER_ID": "123"},
                clear=False,
            ):
                metadata = collect_condor_metadata()
        self.assertTrue(metadata["available"])
        self.assertEqual(metadata["classad"]["ProcId"], "4")
        self.assertNotIn("Owner", metadata["classad"])


if __name__ == "__main__":
    unittest.main()
