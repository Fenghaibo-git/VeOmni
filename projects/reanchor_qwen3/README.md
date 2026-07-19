# Qwen3-0.6B AR / BD / ReAnchor SFT

This project adds an auditable Qwen3-0.6B SFT comparison inside VeOmni:

- `ar`: standard autoregressive next-token SFT.
- `bd`: dFactory-style block diffusion denoising SFT with same-position cross entropy.
- `reanchor`: the same denoising objective as `bd`, with only duplicate anchor query rows changed in the attention mask.

The implementation is intentionally paired: BD and ReAnchor share the same trainer, collator, noising rule, optimizer, dataset, model path, and loss. The only semantic difference is the anchor-row visibility mask.

Run commands from the VeOmni repository root. Paths beginning with
`../../../../` are deliberately relative to that root so they remain valid
when the complete storage tree is moved.

## Current Weight Gate

The configured model path is:

```text
../../../../models/Qwen3-0.6B-Base
```

Run the verifier before any real training:

```bash
conda run -n oc_hf python \
  projects/reanchor_qwen3/scripts/verify_qwen3_0_6b_weights.py \
  ../../../../models/Qwen3-0.6B-Base
```

Training should be treated as blocked until that check passes. The expected healthy state is a Qwen3 config/tokenizer plus real safetensors tensors, not a Git LFS pointer.

## Entry Point

Use the same script for all modes:

```bash
PYTHONPATH=. torchrun --nproc_per_node=1 \
  tasks/train_reanchor_qwen3.py \
  projects/reanchor_qwen3/configs/qwen3_0_6b_ar_sft.yaml
```

Swap the YAML for BD or ReAnchor:

```text
projects/reanchor_qwen3/configs/qwen3_0_6b_bd_sft.yaml
projects/reanchor_qwen3/configs/qwen3_0_6b_reanchor_sft.yaml
```

The configs default to `attn_implementation: eager` because Qwen3 custom additive mask semantics must be verified before enabling fused attention.

## Data Expectations

The default configs read the canonical cleaned Dolci dataset at
`../../../../datasets/processed/Dolci-Instruct-SFT-veomni-clean/data`. It uses
VeOmni conversation records with `messages` and per-message `loss_mask`
fields, matching VeOmni's existing `conversation` transform. Plaintext data
also works by changing:

```yaml
data:
  data_type: plaintext
  text_keys: content_split
```

For AR, labels are shifted in the trainer. For BD and ReAnchor, labels are same-position denoising labels and only noised target tokens contribute loss.

BD/ReAnchor use the dFactory training layout:

```text
clean_input_ids: [B, n]      # x_0
noisy_input_ids: [B, n]      # x_t, answer target positions replaced by mask_token_id
input_ids:       [B, 2n]     # [x_t, x_0]
position_ids:    [B, 2n]     # [0..n-1, 0..n-1]
labels:          [B, n]      # clean tokens only at noised answer targets, otherwise -100
```

The trainer forwards `input_ids=[x_t, x_0]`, slices `logits[:, :n]`, and computes same-position CE against `labels`. The clean half is context only and never enters the loss.

## Mask Semantics

Let `n` be source sequence length and `block_size` the diffusion block size.

- AR visibility: key position `k` is visible to query `q` iff `k <= q`.
- BD visibility is built over `[N_0..N_n-1, C_0..C_n-1]`, where `N` is the noisy view and `C` is the clean view. A noisy query sees its current noisy block plus previous clean blocks. A clean query sees clean blocks up to its current block. Clean queries never see noisy keys.
- ReAnchor visibility starts from concat BD, then resets the duplicate logical anchor rows `N_a` and `C_a` to self-only. Non-anchor rows remain byte-identical to BD. Anchor columns are not removed for non-anchor rows.

By default, the anchor row is the sequence's first valid token (`anchor_policy: first_valid_token`, `anchor_index: 0`). This matches the paper's inherited first-token anchor and should be the main rebuttal setting.

For controls, `anchor_policy: fixed_position` with `anchor_index: N` selects the Nth valid token. The legacy block-local controls are available as `block_start_each_block` and `block_end_each_block`, but they should not be used as the default ReAnchor setting.

For paired BD/ReAnchor runs, noising is deterministic by default: each example row derives its corruption RNG from the configured seed and row content. This keeps `clean_input_ids`, `noisy_input_ids`, `input_ids=[x_t, x_0]`, `labels`, and `target_mask` identical between BD and ReAnchor when the same data order is used.

## Focused Tests

Run with the requested conda environment:

```bash
conda run -n oc_hf python -m unittest \
  projects.reanchor_qwen3.tests.test_masks \
  projects.reanchor_qwen3.tests.test_collator_losses
```

The tests cover:

- AR causal visibility.
- dFactory-style concat BD visibility over `[x_t, x_0]`.
- ReAnchor duplicate anchor rows `N_a` and `C_a` self-only.
- Anchor column preservation for non-anchor rows.
- Non-anchor row equality with BD.
- Padding and partial-block safety.
- Additive mask shape and dtype.
- AR next-token and BD same-position loss behavior.
