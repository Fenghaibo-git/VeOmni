import math

import pytest
import torch

from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from veomni.models.transformers.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from veomni.models.transformers.qwen3_router.modeling_qwen3_router import (
    Qwen3RouterForCausalLM,
    _get_compiled_flex_attention,
    _router_has_past,
    create_router_past_block_mask,
    online_softmax_merge_local_self,
    repeat_kv,
)


def _tiny_config(**router_overrides):
    router_config = {
        "router_hidden_size": 16,
        "router_sink_size": 2,
        "router_window_size": 4,
        "router_kl_chunk_size": 4,
    }
    router_config.update(router_overrides)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        attention_dropout=0.0,
        use_sliding_window=False,
        sliding_window=None,
        max_window_layers=2,
        tie_word_embeddings=True,
        **router_config,
    )
    config.architectures = ["Qwen3RouterForCausalLM"]
    config._attn_implementation = "eager"
    return config


def test_router_copy_preserves_qwen3_backbone_state_shapes():
    base_config = _tiny_config()
    base_config.architectures = ["Qwen3ForCausalLM"]
    base_model = Qwen3ForCausalLM(base_config)
    router_model = Qwen3RouterForCausalLM(_tiny_config())

    base_shapes = {name: tuple(tensor.shape) for name, tensor in base_model.state_dict().items()}
    router_shapes = {name: tuple(tensor.shape) for name, tensor in router_model.state_dict().items()}

    assert {name: shape for name, shape in base_shapes.items() if router_shapes.get(name) != shape} == {}
    extra_keys = set(router_shapes).difference(base_shapes)
    assert extra_keys
    assert all(name.startswith("router_head.") for name in extra_keys)

    trainable_names = [name for name, parameter in router_model.named_parameters() if parameter.requires_grad]
    assert trainable_names
    assert all(name.startswith("router_head.") for name in trainable_names)


def test_router_features_are_causal_segment_aware_and_include_context_coverage():
    model = Qwen3RouterForCausalLM(_tiny_config(router_window_size=2))
    input_embeddings = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]]
    )
    full_hidden_states = torch.tensor(
        [[[11.0, 12.0], [13.0, 14.0], [15.0, 16.0], [17.0, 18.0], [19.0, 20.0]]]
    )
    position_ids = torch.tensor([[0, 1, 0, 1, 2]])
    valid_token_mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.bool)

    features = model._build_router_features(
        input_embeddings,
        full_hidden_states,
        position_ids,
        valid_token_mask,
    )

    history = features[..., :2]
    current_embedding = features[..., 2:4]
    context = features[..., 4:]
    torch.testing.assert_close(
        history,
        torch.tensor([[[0.0, 0.0], [11.0, 12.0], [0.0, 0.0], [15.0, 16.0], [0.0, 0.0]]]),
    )
    torch.testing.assert_close(
        current_embedding[:, :4],
        input_embeddings[:, :4],
    )
    assert torch.equal(features[:, -1], torch.zeros_like(features[:, -1]))

    log_denominator = math.log1p(model.config.max_position_embeddings)
    expected_context = torch.tensor(
        [
            [math.log1p(1) / log_denominator, 1.0],
            [math.log1p(2) / log_denominator, 1.0],
            [math.log1p(1) / log_denominator, 1.0],
            [math.log1p(2) / log_denominator, 1.0],
            [0.0, 0.0],
        ]
    ).unsqueeze(0)
    torch.testing.assert_close(context, expected_context)


def test_router_weighted_bce_uses_hard_targets_and_global_token_mean():
    model = Qwen3RouterForCausalLM(_tiny_config(router_auto_positive_weight=True))
    router_logits = torch.tensor([[0.2, -0.4, 0.8, -1.0]])
    router_targets = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    router_divergence = torch.tensor([[0.2, 0.01, 0.03, 0.04]])
    valid_token_mask = torch.ones_like(router_targets, dtype=torch.bool)

    loss, metrics = model._compute_router_loss(
        router_logits,
        router_targets,
        router_divergence,
        valid_token_mask,
        labels=None,
    )

    expected_per_token = torch.nn.functional.binary_cross_entropy_with_logits(
        router_logits,
        router_targets,
        reduction="none",
    )
    expected_loss = (expected_per_token * torch.tensor([[3.0, 1.0, 1.0, 1.0]])).mean()
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(metrics["target_rate"], torch.tensor(0.25))
    torch.testing.assert_close(metrics["prediction_rate_at_0_5"], torch.tensor(0.5))
    torch.testing.assert_close(metrics["mean_divergence"], router_divergence.mean())
    torch.testing.assert_close(metrics["effective_positive_weight"], torch.tensor(3.0))


def test_router_target_only_mask_is_shifted_to_the_deciding_position():
    model = Qwen3RouterForCausalLM(
        _tiny_config(
            router_auto_positive_weight=False,
            router_positive_weight=1.0,
            router_target_only=True,
        )
    )
    router_logits = torch.zeros(1, 4)
    router_targets = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
    router_divergence = torch.ones_like(router_targets)
    valid_token_mask = torch.ones_like(router_targets, dtype=torch.bool)
    labels = torch.tensor([[-100, -100, 17, -100]])

    loss, metrics = model._compute_router_loss(
        router_logits,
        router_targets,
        router_divergence,
        valid_token_mask,
        labels,
    )

    # labels[:, 2] is predicted from position 1, so only router_logits[:, 1]
    # participates in the loss.
    torch.testing.assert_close(loss, torch.tensor(math.log(2.0)))
    torch.testing.assert_close(metrics["target_rate"], torch.tensor(1.0))


def test_online_softmax_merge_matches_dense_reference():
    generator = torch.Generator().manual_seed(7)
    batch_size, num_heads, sequence_length, past_length, head_dim = 2, 3, 5, 4, 6
    past_scores = torch.randn(
        batch_size, num_heads, sequence_length, past_length, generator=generator, dtype=torch.float64
    )
    past_values = torch.randn(
        batch_size, num_heads, sequence_length, past_length, head_dim, generator=generator, dtype=torch.float64
    )
    self_score = torch.randn(batch_size, num_heads, sequence_length, generator=generator, dtype=torch.float64)
    self_value = torch.randn(
        batch_size, num_heads, sequence_length, head_dim, generator=generator, dtype=torch.float64
    )
    empty_past_mask = torch.zeros(batch_size, sequence_length, dtype=torch.bool)
    empty_past_mask[:, 0] = True
    valid_token_mask = torch.ones(batch_size, sequence_length, dtype=torch.bool)
    valid_token_mask[1, -1] = False

    past_lse = torch.logsumexp(past_scores, dim=-1)
    past_output = (
        torch.softmax(past_scores, dim=-1)[..., None] * past_values
    ).sum(dim=-2)
    merged_output, merged_lse = online_softmax_merge_local_self(
        past_output,
        past_lse,
        self_score,
        self_value,
        empty_past_mask,
        valid_token_mask,
    )

    reference_past_scores = past_scores.masked_fill(empty_past_mask[:, None, :, None], float("-inf"))
    reference_scores = torch.cat((reference_past_scores, self_score[..., None]), dim=-1)
    reference_values = torch.cat((past_values, self_value[..., None, :]), dim=-2)
    reference_output = (
        torch.softmax(reference_scores, dim=-1)[..., None] * reference_values
    ).sum(dim=-2)
    reference_output = reference_output.masked_fill(~valid_token_mask[:, None, :, None], 0.0)
    reference_lse = torch.logsumexp(reference_scores, dim=-1)

    torch.testing.assert_close(merged_output, reference_output, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(merged_lse, reference_lse.float(), rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention forward requires CUDA")
def test_flex_past_mask_and_gqa_merge_match_dense_reference():
    torch.manual_seed(9)
    batch_size, num_query_heads, num_kv_heads, sequence_length, head_dim = 2, 4, 2, 9, 16
    sink_size, window_size = 2, 4
    position_ids = torch.tensor(
        [
            list(range(sequence_length)),
            [0, 1, 2, 0, 1, 2, 0, 0, 0],
        ],
        device="cuda",
    )
    valid_token_mask = torch.tensor(
        [
            [1] * sequence_length,
            [1, 1, 1, 1, 1, 1, 0, 0, 0],
        ],
        dtype=torch.bool,
        device="cuda",
    )
    query = torch.randn(
        batch_size, num_query_heads, sequence_length, head_dim, device="cuda", dtype=torch.bfloat16
    )
    full_key = torch.randn(
        batch_size, num_kv_heads, sequence_length, head_dim, device="cuda", dtype=torch.bfloat16
    )
    full_value = torch.randn_like(full_key)
    local_key = torch.randn_like(full_key)
    local_value = torch.randn_like(full_key)
    scale = head_dim**-0.5

    block_mask = create_router_past_block_mask(
        position_ids, valid_token_mask, sink_size=sink_size, window_size=window_size
    )
    past_output, past_lse = _get_compiled_flex_attention()(
        query,
        full_key,
        full_value,
        block_mask=block_mask,
        scale=scale,
        enable_gqa=True,
        return_lse=True,
        kernel_options={"ROWS_GUARANTEED_SAFE": False},
    )
    local_key_by_query_head = repeat_kv(local_key, num_query_heads // num_kv_heads)
    local_value_by_query_head = repeat_kv(local_value, num_query_heads // num_kv_heads)
    self_score = (query.float() * local_key_by_query_head.float()).sum(dim=-1) * scale
    has_past = _router_has_past(position_ids, valid_token_mask, sink_size, window_size)
    actual_output, actual_lse = online_softmax_merge_local_self(
        past_output,
        past_lse,
        self_score,
        local_value_by_query_head,
        empty_past_mask=~has_past,
        valid_token_mask=valid_token_mask,
    )

    full_key_by_query_head = repeat_kv(full_key, num_query_heads // num_kv_heads)
    full_value_by_query_head = repeat_kv(full_value, num_query_heads // num_kv_heads)
    dense_past_scores = torch.einsum(
        "bhqd,bhkd->bhqk", query.float(), full_key_by_query_head.float()
    ) * scale
    q_position = position_ids[:, :, None]
    kv_position = position_ids[:, None, :]
    segment_ids = position_ids.eq(0).to(torch.int64).cumsum(dim=-1)
    same_segment = segment_ids[:, :, None] == segment_ids[:, None, :]
    dense_allowed = (
        valid_token_mask[:, :, None]
        & valid_token_mask[:, None, :]
        & same_segment
        & (kv_position < q_position)
        & ((kv_position < sink_size) | (kv_position >= q_position - window_size + 1))
    )
    dense_past_scores = dense_past_scores.masked_fill(~dense_allowed[:, None], float("-inf"))
    dense_scores = torch.cat((dense_past_scores, self_score[..., None]), dim=-1)
    dense_values = torch.cat(
        (
            full_value_by_query_head[:, :, None].expand(-1, -1, sequence_length, -1, -1).float(),
            local_value_by_query_head[:, :, :, None, :].float(),
        ),
        dim=-2,
    )
    expected_output = (
        torch.softmax(dense_scores, dim=-1)[..., None] * dense_values
    ).sum(dim=-2)
    expected_output = expected_output.masked_fill(~valid_token_mask[:, None, :, None], 0.0)
    expected_lse = torch.logsumexp(dense_scores, dim=-1)

    valid_heads = valid_token_mask[:, None, :].expand(-1, num_query_heads, -1)
    torch.testing.assert_close(actual_output.float(), expected_output, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual_lse[valid_heads], expected_lse[valid_heads], rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention forward requires CUDA")
def test_flex_attention_qwen3_shape_has_no_unsafe_row_nan():
    """Regress the Torch 2.7.1 T=116/GQA failure seen with the unsafe-row hint."""
    torch.manual_seed(10)
    batch_size, num_query_heads, num_kv_heads, sequence_length, head_dim = 1, 16, 8, 116, 128
    position_ids = torch.arange(sequence_length, device="cuda").unsqueeze(0)
    valid_token_mask = torch.ones_like(position_ids, dtype=torch.bool)
    query = torch.randn(
        batch_size, num_query_heads, sequence_length, head_dim, device="cuda", dtype=torch.bfloat16
    )
    full_key = torch.randn(
        batch_size, num_kv_heads, sequence_length, head_dim, device="cuda", dtype=torch.bfloat16
    )
    full_value = torch.randn_like(full_key)
    block_mask = create_router_past_block_mask(
        position_ids,
        valid_token_mask,
        sink_size=4,
        window_size=128,
    )

    past_output, past_lse = _get_compiled_flex_attention()(
        query,
        full_key,
        full_value,
        block_mask=block_mask,
        scale=head_dim**-0.5,
        enable_gqa=True,
        return_lse=True,
        # Torch 2.7.1 can return NaNs for this exact shape when this hint is True,
        # even though the block mask supplies a safe dummy diagonal.
        kernel_options={"ROWS_GUARANTEED_SAFE": False},
    )

    assert torch.isfinite(past_output).all()
    assert torch.isfinite(past_lse).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention forward requires CUDA")
def test_local_shadow_degenerates_to_local_self_with_no_readable_past():
    torch.manual_seed(11)
    batch_size, num_query_heads, num_kv_heads, sequence_length, head_dim = 1, 4, 2, 7, 16
    position_ids = torch.arange(sequence_length, device="cuda").unsqueeze(0)
    valid_token_mask = torch.ones_like(position_ids, dtype=torch.bool)
    query = torch.randn(
        batch_size, num_query_heads, sequence_length, head_dim, device="cuda", dtype=torch.bfloat16
    )
    full_key = torch.randn(
        batch_size, num_kv_heads, sequence_length, head_dim, device="cuda", dtype=torch.bfloat16
    )
    full_value = torch.randn_like(full_key)
    local_key = torch.randn_like(full_key)
    local_value = torch.randn_like(full_key)
    block_mask = create_router_past_block_mask(
        position_ids,
        valid_token_mask,
        sink_size=0,
        window_size=1,
    )
    past_output, past_lse = _get_compiled_flex_attention()(
        query,
        full_key,
        full_value,
        block_mask=block_mask,
        scale=head_dim**-0.5,
        enable_gqa=True,
        return_lse=True,
        kernel_options={"ROWS_GUARANTEED_SAFE": False},
    )
    local_key_by_query_head = repeat_kv(local_key, num_query_heads // num_kv_heads)
    local_value_by_query_head = repeat_kv(local_value, num_query_heads // num_kv_heads)
    self_score = (query.float() * local_key_by_query_head.float()).sum(dim=-1) * head_dim**-0.5

    actual_output, actual_lse = online_softmax_merge_local_self(
        past_output,
        past_lse,
        self_score,
        local_value_by_query_head,
        empty_past_mask=torch.ones_like(valid_token_mask),
        valid_token_mask=valid_token_mask,
    )

    torch.testing.assert_close(actual_output, local_value_by_query_head)
    torch.testing.assert_close(actual_lse, self_score)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention forward requires CUDA")
def test_local_shadow_matches_full_when_window_covers_complete_history():
    torch.manual_seed(12)
    model = (
        Qwen3RouterForCausalLM(
            _tiny_config(
                router_sink_size=0,
                router_window_size=64,
                router_return_hidden_states=True,
            )
        )
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    input_ids = torch.randint(0, model.config.vocab_size, (1, 16), device="cuda")
    attention_mask = torch.ones_like(input_ids)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

    assert outputs.full_hidden_states is not None
    assert outputs.local_hidden_states is not None
    torch.testing.assert_close(
        outputs.local_hidden_states.float(),
        outputs.full_hidden_states.float(),
        rtol=2e-2,
        atol=2e-2,
    )
    assert outputs.router_divergence.max().item() < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention forward requires CUDA")
def test_router_cuda_forward_and_backward_are_finite():
    torch.manual_seed(13)
    model = Qwen3RouterForCausalLM(_tiny_config()).cuda().to(torch.bfloat16).train()
    input_ids = torch.randint(0, model.config.vocab_size, (1, 16), device="cuda")
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :4] = -100

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
    backbone_dtypes = {
        parameter.dtype
        for name, parameter in model.named_parameters()
        if not name.startswith("router_head.")
    }
    router_dtypes = {parameter.dtype for parameter in model.router_head.parameters()}
    assert backbone_dtypes == {torch.bfloat16}
    assert router_dtypes == {torch.float32}
    assert outputs.router_logits.dtype == torch.float32
    assert outputs.router_logits.shape == input_ids.shape
    assert outputs.router_targets.shape == input_ids.shape
    assert outputs.router_divergence.shape == input_ids.shape
    assert torch.isfinite(outputs.loss)
    assert torch.isfinite(outputs.router_logits).all()
    assert torch.isfinite(outputs.router_targets).all()
    assert torch.isfinite(outputs.router_divergence).all()
    assert torch.equal(outputs.router_targets, outputs.router_targets.bool())
    assert torch.isfinite(outputs.router_target_rate)
    assert torch.isfinite(outputs.router_prediction_rate_at_0_5)
    assert torch.isfinite(outputs.router_mean_divergence)
    assert torch.isfinite(outputs.router_effective_positive_weight)
    assert set(outputs.training_metrics) == {
        "router/target_rate",
        "router/prediction_rate_at_0_5",
        "router/mean_kl",
        "router/positive_weight",
    }

    outputs.loss.backward()
    gradients = {
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    assert gradients
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients.values())
