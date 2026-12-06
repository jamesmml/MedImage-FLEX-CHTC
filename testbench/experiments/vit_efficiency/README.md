# Matched ViT efficiency experiment on CHTC

This side experiment measures the paper's intended efficiency claim: a frozen
encoder pays for feature extraction once and reuses the embeddings, whereas a
fully fine-tuned encoder repeats training for every downstream analysis.

## Controlled comparison

- Model: pinned `google/vit-base-patch16-224-in21k` revision
  `b4569560a39a0f1af58e3ddaf17facf20ab919b0`.
- Datasets: HAM10000 multiclass classification and CheXpert multilabel
  classification, each using the existing approximately 5,000-sample selected
  cohort and exactly five grouped outer folds.
- Frozen arm: fresh cohort-only ViT extraction, unit-normalized 768-dimensional
  embeddings, then the existing 15-trial, three-inner-fold logistic probe.
- Fine-tuned arm: learning rate and epoch count are selected independently using
  grouped training-only validation inside each outer fold. The ViT is then
  reinitialized, trained on the complete outer-training split for the selected
  epoch count, and evaluated once on that fold's test split.
- HAM10000 uses class-weighted cross-entropy. CheXpert uses positive-weighted
  binary cross-entropy and a fixed 0.5 decision threshold.
- Native pinned ViT preprocessing is used without augmentation. This keeps the
  experiment focused on the compute strategy rather than augmentation policy.

The full wrapper runs the frozen and fine-tuned arms sequentially in one Condor
job. It prefetches the pinned checkpoint before either timer begins, so network
download time is excluded and both arms use the same GPU, node, container, and
software environment.

## Timing and hardware records

Wall time uses `time.perf_counter`. CUDA is synchronized at model-load,
extraction, training-epoch, validation, and test timing boundaries. Each result
records:

- total method and component wall time plus one-GPU hours;
- process peak RSS and PyTorch peak allocated/reserved GPU memory;
- GPU name, memory, compute capability, CUDA/cuDNN/PyTorch versions, and observed
  model device;
- CPU model, available cores, cgroup-aware memory, Condor ClassAd fields, package
  versions, dataset fingerprints, manifest/sample hashes, and an experiment-code
  hash.

The summary refuses to compare different Condor jobs, GPU profiles, packages,
configs, checkpoints, code hashes, manifests, sample order, folds, or dataset
fingerprints. It also rejects pilot results.

## Submit

Replace the token placeholder in `vit-efficiency.sub`, then submit both datasets:

```bash
condor_submit vit-efficiency.sub
```

For one tuning-only feasibility job that never evaluates the outer test fold,
temporarily change the arguments and replace the dataset queue block with
`queue 1`:

```text
arguments = pilot ham10000 0
```

The arms also remain independently runnable from an unpacked CHTC job sandbox:

```bash
export PYTHONPATH="$PWD/testbench"
config=testbench/experiments/vit_efficiency/config.example.json

conda run -s -n base python -m experiments.vit_efficiency.prefetch \
  --config "$config"
conda run -s -n base python -m experiments.vit_efficiency.run_frozen \
  --config "$config" --dataset ham10000
conda run -s -n base python -m experiments.vit_efficiency.run_finetune \
  --config "$config" --dataset ham10000 --pilot-fold 0
```

Omit `--pilot-fold 0` for the complete five-fold fine-tuning run.

## Outputs and cost model

Each dataset job transfers its frozen result, fine-tuning result, OOF predictions,
manifest, `efficiency_summary.json`, and `cumulative_compute.csv`. The summary
reports cumulative seconds for one through ten repeated analyses:

```text
C_frozen(n) = C_model_load+extraction + n * C_probe
C_finetune(n) = n * C_complete_nested_finetuning
```

`C_complete_nested_finetuning` includes training-only hyperparameter/epoch
selection and all five final outer-fold fits. Dataset preparation and checkpoint
prefetch are excluded from both method costs and retained separately in the raw
records.
