from collections import defaultdict
from typing import Any

import torch
from transformers.modeling_outputs import ModelOutput

from veomni.data import build_chat_template, build_data_transform
from veomni.distributed.clip_grad_norm import veomni_clip_grad_norm
from veomni.models import build_tokenizer
from veomni.ops.batch_invariant_ops import set_batch_invariant_mode
from veomni.trainer.base import BaseTrainer, VeOmniIter
from veomni.utils import helper
from veomni.utils.device import synchronize
from veomni.utils.loss_utils import count_loss_token, mean_global_loss

from .collator import ReAnchorCollator
from .config import ReAnchorArguments
from .losses import autoregressive_next_token_loss, same_position_denoising_loss
from .qwen_masking import build_qwen_flex_block_mask


logger = helper.create_logger(__name__)


class ReAnchorTrainer:
    base: BaseTrainer

    def __init__(self, args: ReAnchorArguments):
        self.args = args
        self.base = BaseTrainer.__new__(BaseTrainer)
        self.base.args = args

        self.base._setup()
        self.base._build_model()
        self.base._freeze_model_module()
        self._build_model_assets()
        self._build_data_transform()
        self.base._build_dataset()
        self._build_collate_fn()
        self.base._build_dataloader()
        self.base._build_parallelized_model()
        self.base._build_optimizer()
        self.base._build_lr_scheduler()
        self.base._build_training_context()
        self.base._init_callbacks()

    def _build_model_assets(self) -> None:
        args: ReAnchorArguments = self.base.args
        model_config = self.base.model_config
        self.base.tokenizer = build_tokenizer(args.model.tokenizer_path)
        if args.data.data_type == "plaintext":
            self.base.model_assets = [model_config, self.base.tokenizer]
            self.base.chat_template = None
        else:
            self.base.chat_template = build_chat_template(args.data.chat_template, self.base.tokenizer)
            self.base.model_assets = [model_config, self.base.chat_template]

    def _build_data_transform(self) -> None:
        args: ReAnchorArguments = self.base.args
        if args.data.data_type == "plaintext":
            self.base.data_transform = build_data_transform(
                args.data.data_type,
                tokenizer=self.base.tokenizer,
                max_seq_len=args.data.max_seq_len,
                text_keys=args.data.text_keys,
            )
        else:
            self.base.data_transform = build_data_transform(
                args.data.data_type,
                tokenizer=self.base.tokenizer,
                chat_template=self.base.chat_template,
                max_seq_len=args.data.max_seq_len,
                text_keys=args.data.text_keys,
            )

    def _build_collate_fn(self) -> None:
        args: ReAnchorArguments = self.base.args
        tokenizer = self.base.tokenizer
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id or eos_token_id.")

        self.base.collate_fn = ReAnchorCollator(
            mode=args.reanchor.mode,
            max_seq_len=args.data.max_seq_len,
            pad_token_id=pad_token_id,
            block_size=args.reanchor.block_size,
            anchor_policy=args.reanchor.anchor_policy,
            anchor_index=args.reanchor.anchor_index,
            mask_token_id=args.reanchor.mask_token_id,
            noise_prob_low=args.reanchor.noise_prob_low,
            noise_prob_high=args.reanchor.noise_prob_high,
            force_one_mask=args.reanchor.force_one_mask,
            deterministic_noising=args.reanchor.deterministic_noising,
            use_qwen_mask_dict=args.reanchor.use_qwen_mask_dict,
            mask_dtype=args.reanchor.mask_dtype,
            seed=args.train.seed,
        )

    def on_train_begin(self) -> None:
        self.base.on_train_begin()

    def on_train_end(self) -> None:
        self.base.on_train_end()

    def on_epoch_begin(self) -> None:
        self.base.on_epoch_begin()

    def on_epoch_end(self) -> None:
        self.base.on_epoch_end()

    def on_step_begin(self, micro_batches=None) -> None:
        self.base.on_step_begin(micro_batches=micro_batches)

    def on_step_end(self, loss=None, loss_dict=None, grad_norm=None) -> None:
        self.base.on_step_end(loss=loss, loss_dict=loss_dict, grad_norm=grad_norm)

    def _compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        mode = self.args.reanchor.mode
        if mode == "ar":
            return autoregressive_next_token_loss(logits, labels)
        if mode in {"bd", "reanchor"}:
            noisy_logits = logits[:, : labels.size(1), :].contiguous()
            return same_position_denoising_loss(noisy_logits, labels)
        raise ValueError(f"Unsupported mode: {mode}")

    def forward_backward_step(self, micro_batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        micro_batch = self.base.preforward(micro_batch)
        labels = micro_batch.pop("labels")
        qwen_attention_mask = micro_batch.pop("qwen_attention_mask", None)
        if (
            qwen_attention_mask is None
            and self.args.reanchor.use_qwen_mask_dict
            and self.args.reanchor.mask_dtype == "flex_block_mask"
        ):
            qwen_attention_mask = build_qwen_flex_block_mask(
                mode=self.args.reanchor.mode,
                attention_mask=micro_batch["attention_mask"],
                block_size=self.args.reanchor.block_size,
                anchor_policy=self.args.reanchor.anchor_policy,
                anchor_index=self.args.reanchor.anchor_index,
            )
        if qwen_attention_mask is not None:
            micro_batch["attention_mask"] = qwen_attention_mask
        micro_batch.pop("clean_input_ids", None)
        micro_batch.pop("noisy_input_ids", None)
        micro_batch.pop("target_mask", None)
        micro_batch.pop("block_ids", None)

        with self.base.model_fwd_context, set_batch_invariant_mode(self.args.train.enable_batch_invariant_mode):
            outputs: ModelOutput = self.base.model(**micro_batch, use_cache=False)

        loss_mean = self._compute_loss(outputs.logits, labels)
        loss_dict = mean_global_loss(
            loss_mean,
            self.base.micro_batch_token_len,
            self.base.micro_batches_token_len,
        )
        loss = torch.stack(list(loss_dict.values())).sum()

        with self.base.model_bwd_context, set_batch_invariant_mode(self.args.train.enable_batch_invariant_mode):
            loss.backward()

        del micro_batch
        return loss, loss_dict

    def train_step(self, data_iterator: Any) -> None:
        args: ReAnchorArguments = self.base.args
        self.base.state.global_step += 1
        micro_batches = next(data_iterator)
        self.on_step_begin(micro_batches=micro_batches)
        synchronize()

        total_loss = 0.0
        total_loss_dict = defaultdict(int)
        self.base.micro_batches_token_len = count_loss_token(micro_batches)
        num_micro_steps = len(micro_batches)

        for micro_step, micro_batch in enumerate(micro_batches):
            self.base.model_reshard(micro_step, num_micro_steps)
            self.base._configure_hsdp_allreduce(micro_step, num_micro_steps)
            self.base.micro_batch_token_len = count_loss_token(micro_batch)
            loss, loss_dict = self.forward_backward_step(micro_batch)
            total_loss += loss.item()
            for key, value in loss_dict.items():
                total_loss_dict[key] += value.item()

        grad_norm = veomni_clip_grad_norm(self.base.model, args.train.optimizer.max_grad_norm)
        self.base.optimizer.step()
        self.base.lr_scheduler.step()
        self.base.optimizer.zero_grad()
        self.on_step_end(loss=total_loss, loss_dict=total_loss_dict, grad_norm=grad_norm)

    def train(self) -> None:
        args: ReAnchorArguments = self.base.args
        self.on_train_begin()
        logger.info(
            f"Rank{args.train.local_rank} Start {args.reanchor.mode} training. "
            f"Start step: {self.base.start_step}. "
            f"Train steps: {args.train_steps}. "
            f"Start epoch: {self.base.start_epoch}. "
            f"Train epochs: {args.train.num_train_epochs}."
        )

        for epoch in range(self.base.start_epoch, args.train.num_train_epochs):
            if hasattr(self.base.train_dataloader, "set_epoch"):
                self.base.train_dataloader.set_epoch(epoch)
            self.base.state.epoch = epoch
            self.on_epoch_begin()
            self.base.data_iterator = VeOmniIter(
                self.base.train_dataloader,
                use_background_prefetcher=args.data.dataloader.use_background_prefetcher,
            )

            for _ in range(self.base.start_step, args.train_steps):
                try:
                    self.train_step(self.base.data_iterator)
                except StopIteration:
                    logger.info(f"epoch:{epoch} Dataloader finished with drop_last {args.data.dataloader.drop_last}")
                    break

            self.on_epoch_end()
            self.base.start_step = 0
            helper.print_device_mem_info(f"VRAM usage after epoch {epoch + 1}")
            if args.data.dataloader.use_background_prefetcher:
                self.base.data_iterator.stop()

        self.on_train_end()
        if args.data.dataloader.use_background_prefetcher:
            self.base.data_iterator.stop()
        synchronize()
        self.base.destroy_distributed()
