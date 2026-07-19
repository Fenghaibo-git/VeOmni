import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from veomni.data.data_loader import build_native_dataloader
from veomni.trainer.base import BaseTrainer
from veomni.trainer.callbacks.checkpoint_callback import CheckpointerCallback
from veomni.trainer.text_trainer import TextTrainer


class _IdentityCollator:
    def __call__(self, features):
        return features


class _StateRecorder:
    def __init__(self):
        self.loaded = []

    def load_state_dict(self, state):
        self.loaded.append(state)


class _FakeCheckpointer:
    def __init__(self, global_step, train_dataloader_state, extra_state=None):
        self.global_step = global_step
        self.train_dataloader_state = train_dataloader_state
        self.extra_state = extra_state or {}

    def wait_for_pending_save(self):
        return None

    def load(self, _path, state, trainable_only=False):
        del trainable_only
        state["extra_state"] = {
            "global_step": self.global_step,
            "lr_scheduler": {"step": self.global_step},
            "train_dataloader": self.train_dataloader_state,
            "environ_meter": {"seen": self.global_step},
            "torch_rng_state": torch.get_rng_state(),
            **self.extra_state,
        }


def _fake_checkpoint_trainer(global_step, train_steps, extra_state=None):
    dataloader = _StateRecorder()
    lr_scheduler = _StateRecorder()
    environ_meter = _StateRecorder()
    trainer = SimpleNamespace(
        args=SimpleNamespace(
            train_steps=train_steps,
            train=SimpleNamespace(
                checkpoint=SimpleNamespace(load_path="checkpoint"),
            ),
            model=SimpleNamespace(lora_config={}),
        ),
        model=object(),
        optimizer=object(),
        checkpointer=_FakeCheckpointer(global_step, {"cursor": global_step}, extra_state=extra_state),
        state=SimpleNamespace(global_step=0),
        train_dataloader=dataloader,
        lr_scheduler=lr_scheduler,
        environ_meter=environ_meter,
        start_epoch=0,
        start_step=0,
    )
    return trainer, dataloader


class TrainingControlFlowTest(unittest.TestCase):
    def test_sampler_drop_last_matches_trainer_epoch_length(self):
        parallel_state = SimpleNamespace(dp_size=8, dp_rank=0, sp_size=1)
        with patch("veomni.data.data_loader.get_parallel_state", return_value=parallel_state):
            loader = build_native_dataloader(
                dataset=list(range(20_661)),
                micro_batch_size=1,
                global_batch_size=8,
                dataloader_batch_size=1,
                max_seq_len=16_384,
                train_steps=2_582,
                dyn_bsz=False,
                num_workers=0,
                drop_last=True,
                pin_memory=False,
                prefetch_factor=None,
                seed=42,
                collate_fn=_IdentityCollator(),
            )
        self.assertTrue(loader.sampler.drop_last)
        self.assertEqual(len(loader.sampler), 2_582)
        self.assertEqual(len(loader), 2_582)

    def test_epoch_boundary_resume_uses_fresh_dataloader(self):
        trainer, dataloader = _fake_checkpoint_trainer(global_step=2_582, train_steps=2_582)
        callback = CheckpointerCallback.__new__(CheckpointerCallback)
        callback.trainer = trainer
        with patch("veomni.trainer.callbacks.checkpoint_callback.dist.barrier"):
            callback._load_checkpoint()
        self.assertEqual(trainer.start_epoch, 1)
        self.assertEqual(trainer.start_step, 0)
        self.assertEqual(dataloader.loaded, [])

    def test_mid_epoch_resume_restores_dataloader_cursor(self):
        trainer, dataloader = _fake_checkpoint_trainer(global_step=1_000, train_steps=2_582)
        callback = CheckpointerCallback.__new__(CheckpointerCallback)
        callback.trainer = trainer
        with patch("veomni.trainer.callbacks.checkpoint_callback.dist.barrier"):
            callback._load_checkpoint()
        self.assertEqual(trainer.start_epoch, 0)
        self.assertEqual(trainer.start_step, 1_000)
        self.assertEqual(dataloader.loaded, [{"cursor": 1_000}])

    def test_resume_restores_optional_python_and_numpy_rng_state(self):
        python_rng_state = (3, (1, 2, 3), None)
        numpy_rng_state = ("MT19937", np.arange(624, dtype=np.uint32), 0, 0, 0.0)
        trainer, _ = _fake_checkpoint_trainer(
            global_step=1_000,
            train_steps=2_582,
            extra_state={
                "python_rng_state": python_rng_state,
                "numpy_rng_state": numpy_rng_state,
                "cuda_rng_state": None,
            },
        )
        callback = CheckpointerCallback.__new__(CheckpointerCallback)
        callback.trainer = trainer
        with (
            patch("veomni.trainer.callbacks.checkpoint_callback.dist.barrier"),
            patch("veomni.trainer.callbacks.checkpoint_callback.random.setstate") as set_python_state,
            patch("veomni.trainer.callbacks.checkpoint_callback.np.random.set_state") as set_numpy_state,
        ):
            callback._load_checkpoint()
        set_python_state.assert_called_once_with(python_rng_state)
        set_numpy_state.assert_called_once()
        restored_numpy_state = set_numpy_state.call_args.args[0]
        self.assertEqual(restored_numpy_state[0], numpy_rng_state[0])
        np.testing.assert_array_equal(restored_numpy_state[1], numpy_rng_state[1])

    def test_stop_iteration_does_not_create_text_trainer_step(self):
        trainer = TextTrainer.__new__(TextTrainer)
        trainer.base = SimpleNamespace(
            args=SimpleNamespace(),
            state=SimpleNamespace(global_step=7),
        )
        with self.assertRaises(StopIteration):
            trainer.train_step(iter(()))
        self.assertEqual(trainer.base.state.global_step, 7)

    def test_stop_iteration_does_not_create_base_trainer_step(self):
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.args = SimpleNamespace()
        trainer.state = SimpleNamespace(global_step=11)
        with self.assertRaises(StopIteration):
            trainer.train_step(iter(()))
        self.assertEqual(trainer.state.global_step, 11)


if __name__ == "__main__":
    unittest.main()
