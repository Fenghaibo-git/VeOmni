from projects.reanchor_qwen3.reanchor_qwen3.config import ReAnchorArguments
from projects.reanchor_qwen3.reanchor_qwen3.trainer import ReAnchorTrainer
from veomni.arguments import parse_args


if __name__ == "__main__":
    args = parse_args(ReAnchorArguments)
    trainer = ReAnchorTrainer(args)
    trainer.train()
