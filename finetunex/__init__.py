"""
FineTuneX — A blazing-fast, production-ready fine-tuning framework for LLMs.
"""

__version__ = "0.3.1"
__author__ = "Your Name"

from finetunex.config import TrainingConfig
from finetunex.trainers.sft_trainer import SFTTrainer as Trainer

__all__ = [
    "TrainingConfig",
    "Trainer",
    "__version__",
]
