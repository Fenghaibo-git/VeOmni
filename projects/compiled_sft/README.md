# Compiled indexed-pickle SFT smoke run

The project reads `data.bin` through a lazy `numpy.memmap` and validates the
entire `index.npz` before training.  The index must begin at zero, contain
strictly contiguous positive-size records, and end at the exact current binary
file size.  A short binary is reported explicitly as an incomplete/in-progress
copy.

From the VeOmni repository root, run the CPU-only loader tests in `oc_hf`:

All `../../../../{models,datasets,ckpts}` paths in this project are relative to
that repository root, so the complete storage tree can be moved as one unit.

```bash
conda run -n oc_hf python -m unittest -v \
  projects.compiled_sft.tests.test_indexed_pickle
```

The configuration uses a 16,384-token maximum sequence length, PyTorch SDPA,
chunked cross entropy, and activation checkpointing.  These choices exercise
the real 16K path without requiring the external `flash_attn` package.

The two-step 8-GPU FSDP2 smoke command is:

```bash
conda run -n oc_hf torchrun --standalone --nproc-per-node=8 \
  tasks/train_compiled_sft.py \
  projects/compiled_sft/configs/qwen3_0_6b_smoke.yaml
```

The YAML defaults to two steps and disables DCP/Hugging Face weight saves.
Normal VeOmni dotted CLI overrides remain available; for example,
`--train.max_steps 4` changes the smoke length.

## Reproducible 16K sampling

The downloaded root manifest describes 140 round-robin shards.  To reproduce
the deliberately simple sampling policy (raw length at most 16K, then global
uniform random sampling without replacement, seed 42), run:

```bash
python projects/compiled_sft/sample_compiled_dataset.py \
  --source-dir ../../../../datasets/Step-3.5-Flash-SFT/compiled/qwen3/general \
  --output-dir ../../../../datasets/processed/sampled_data/qwen3_general_16k_uniform_seed42_n20661 \
  --max-seq-len 16384 \
  --sample-size 20661 \
  --seed 42
```

This is not StepFun sampling logic.  It performs no quality/length weighting,
domain balancing, or deduplication.  It also verifies that every selected
record retains at least one usable causal-LM label.  The output includes the
source global IDs, a per-record CSV, payload hashes, distribution statistics,
and `sample_report.json` so membership can be audited and reproduced.

After sampling, the uncapped three-epoch training config is:

```bash
torchrun --standalone --nproc-per-node=8 \
  tasks/train_compiled_sft.py \
  projects/compiled_sft/configs/qwen3_0_6b_16k_sampled.yaml
```

With global batch size 8, the current floor/drop-last behavior runs 2,582
steps per epoch and consumes 20,656 records per epoch; five records are omitted
from each epoch's independently seeded shuffle. The full run is 7,746 optimizer
steps. One resumable DCP is saved at each epoch boundary, and Hugging Face
weights are exported only for the final checkpoint. The sample remains 20,661
records to match the requested sampling rule exactly.

## Uniform 20% sample of the 16K-eligible pool

There are 1,561,989 records with raw token length at most 16,384. Following the
existing floor convention, `int(1561989 * 0.2) = 312397`. Reproduce the larger
sample with the same global permutation and seed:

```bash
python projects/compiled_sft/sample_compiled_dataset.py \
  --source-dir ../../../../datasets/Step-3.5-Flash-SFT/compiled/qwen3/general \
  --output-dir ../../../../datasets/processed/sampled_data/qwen3_general_16k_uniform_seed42_ratio0p2_n312397 \
  --max-seq-len 16384 \
  --sample-size 312397 \
  --seed 42
```

The first 20,661 selected global IDs are exactly the smaller sample above; the
larger dataset is a deterministic extension rather than a new unrelated draw.
Train Qwen3-0.6B for three epochs with:

```bash
torchrun --standalone --nproc-per-node=8 \
  tasks/train_compiled_sft.py \
  projects/compiled_sft/configs/qwen3_0_6b_16k_uniform20_n312397.yaml
```

With global batch size 8 and `drop_last=true`, this configuration consumes
312,392 records and runs 39,049 optimizer steps per epoch. The three epoch
checkpoints are at global steps 39,049, 78,098, and 117,147.

## Approximately 0.4B raw-token uniform sample

The first 95,240 records in the same seed-42 uniform permutation contain
400,001,943 raw tokens. Materialize this fixed-size sample with:

```bash
python projects/compiled_sft/sample_compiled_dataset.py \
  --source-dir ../../../../datasets/Step-3.5-Flash-SFT/compiled/qwen3/general \
  --output-dir ../../../../datasets/processed/sampled_data/qwen3_general_16k_uniform_seed42_target400m_n95240 \
  --max-seq-len 16384 \
  --sample-size 95240 \
  --seed 42
```

Train Qwen3-0.6B for three epochs with:

```bash
torchrun --standalone --nproc-per-node=8 \
  tasks/train_compiled_sft.py \
  projects/compiled_sft/configs/qwen3_0_6b_16k_target400m_n95240.yaml
```

The sample count is divisible by global batch size 8, so every epoch consumes
all 95,240 records in 11,905 optimizer steps. The three epoch checkpoints are
at global steps 11,905, 23,810, and 35,715.

Use the same dataset to train Qwen3-1.7B with the identical optimizer and
checkpoint schedule:

```bash
torchrun --standalone --nproc-per-node=8 \
  tasks/train_compiled_sft.py \
  projects/compiled_sft/configs/qwen3_1_7b_16k_target400m_n95240.yaml
```
