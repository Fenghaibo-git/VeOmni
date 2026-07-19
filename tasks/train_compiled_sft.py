"""Train text SFT directly from compiled indexed-pickle records."""

import sys
from pathlib import Path


# ``torchrun tasks/train_compiled_sft.py`` puts ``tasks/`` rather than the
# repository root on ``sys.path``.  Make the project plugin import independent
# of whether VeOmni itself was installed in editable mode.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.compiled_sft import COMPILED_DATASET_NAME, COMPILED_DATA_TYPE  # noqa: E402  # registers plugins
from veomni.arguments import VeOmniArguments, parse_args  # noqa: E402
from veomni.models import build_tokenizer  # noqa: E402
from veomni.trainer.text_trainer import TextTrainer  # noqa: E402


class CompiledSFTTrainer(TextTrainer):
    """Text trainer that does not build an unused chat template."""

    def _build_model_assets(self):
        args = self.base.args
        self.base.tokenizer = build_tokenizer(args.model.tokenizer_path)
        self.base.chat_template = None
        self.base.model_assets = [self.base.model_config, self.base.tokenizer]


def configure_compiled_sft(args: VeOmniArguments) -> VeOmniArguments:
    # These values are intentionally assigned after parsing: DataArguments'
    # public Literal remains unchanged, while the project registries supply the
    # custom implementation.  Keep datasets_type="mapping" so BaseTrainer uses
    # dataset length (divided by DP size) when it computes fixed-batch steps.
    args.data.data_type = COMPILED_DATA_TYPE
    args.data.datasets_type = "mapping"
    args.data.dataset_name = COMPILED_DATASET_NAME
    return args


if __name__ == "__main__":
    parsed_args = configure_compiled_sft(parse_args(VeOmniArguments))
    CompiledSFTTrainer(parsed_args).train()
