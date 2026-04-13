"""
最小 RAT 训练/推理脚本
- 支持单机单卡与 torchrun 多卡 (DDP)
- 数据：随机 token，用于快速验证管线与 loss.backward
- 依赖：环境变量 RAT_ROOT 指向 RAT 仓库根目录；RAT chunk_size 需整除 seq_len
示例：
  torchrun --standalone --nproc_per_node=2 tasks/omni/train_rat.py --seq-len 256 --chunk-size 64
"""

import argparse
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import set_seed

from veomni.models.rat import RATForCausalLM, RatConfig


class RandomDataset(Dataset):
    def __init__(self, vocab_size: int, seq_len: int, steps: int):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.steps = steps

    def __len__(self):
        return self.steps

    def __getitem__(self, idx):
        del idx
        tokens = torch.randint(low=0, high=self.vocab_size, size=(self.seq_len,), dtype=torch.long)
        return tokens


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--ngroups", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    return parser.parse_args()


def main():
    args = parse_args()
    use_dist = int(os.environ.get("WORLD_SIZE", 1)) > 1
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if use_dist:
        dist.init_process_group(backend=backend)
    rank = dist.get_rank() if use_dist else 0
    is_main = rank == 0

    device = torch.device("cuda", args.local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)
    set_seed(args.seed + rank)

    assert args.seq_len % args.chunk_size == 0, "seq_len 必须能整除 chunk_size"

    config = RatConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        chunk_size=args.chunk_size,
        ngroups=args.ngroups,
        max_position_embeddings=args.seq_len,
    )
    model = RATForCausalLM(config).to(device)
    if use_dist:
        model = DDP(model, device_ids=[args.local_rank] if torch.cuda.is_available() else None)

    dataset = RandomDataset(args.vocab_size, args.seq_len, steps=args.steps)
    sampler = DistributedSampler(dataset) if use_dist else None
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(1):
        if use_dist:
            sampler.set_epoch(epoch)
        for step, batch in enumerate(dataloader):
            batch = batch.to(device)
            outputs = model(batch, labels=batch)
            loss = outputs.loss
            loss.backward()
            optim.step()
            optim.zero_grad()
            if is_main and step % 5 == 0:
                print(f"[epoch {epoch} step {step}] loss: {loss.item():.4f}")

    # 简单推理检查
    if is_main:
        model.eval()
        with torch.no_grad():
            prompt = torch.randint(low=0, high=args.vocab_size, size=(1, args.chunk_size), device=device)
            logits = model(prompt).logits[:, -1]
            next_token = torch.argmax(logits, dim=-1)
            print("prompt shape:", tuple(prompt.shape), "next token:", next_token.item())

    if use_dist:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

