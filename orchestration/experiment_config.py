# orchestration/experiment_config.py

from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    retrieval_mode: str = "hybrid"
    enable_guardrail: bool = True
    evaluation_mode = False


CONFIG = ExperimentConfig()