"""Three-stage training pipeline (Section 3.2, Table 5).

Stage 1: Pre-training with large-batch contrastive learning (16K batch)
Stage 2: Fine-tuning with hard negatives (7 per query, 512 batch)
Stage 3: Multitask generalization (classification + clustering, 512 batch)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TrainingStage(Enum):
    PRETRAINING = "pretraining"
    FINETUNING = "finetuning"
    MULTITASK = "multitask"


@dataclass
class StageConfig:
    """Configuration for a training stage (from Table 5)."""

    learning_rate: float = 1e-5
    warmup_steps: int = 500
    batch_size: int = 512
    max_steps: int | None = None  # None = use epochs
    max_length: int = 512
    epochs: int | None = None  # None = use max_steps
    temperature: float = 0.02
    weight_decay: float = 0.01
    hard_negatives_per_query: int = 0


# Table 5 hyperparameters exactly as published
STAGE_CONFIGS: dict[TrainingStage, StageConfig] = {
    TrainingStage.PRETRAINING: StageConfig(
        learning_rate=1e-5,
        warmup_steps=1000,
        batch_size=16384,
        max_steps=6000,
        max_length=512,
        epochs=None,
        temperature=0.02,
        weight_decay=0.01,
        hard_negatives_per_query=0,
    ),
    TrainingStage.FINETUNING: StageConfig(
        learning_rate=1e-5,
        warmup_steps=500,
        batch_size=512,
        max_steps=None,
        max_length=512,
        epochs=3,
        temperature=0.02,
        weight_decay=0.01,
        hard_negatives_per_query=7,
    ),
    TrainingStage.MULTITASK: StageConfig(
        learning_rate=1e-5,
        warmup_steps=500,
        batch_size=512,
        max_steps=None,
        max_length=512,
        epochs=3,
        temperature=0.02,
        weight_decay=0.01,
        hard_negatives_per_query=7,
    ),
}


# Data sources per stage (Section 3.2)
STAGE_DATA: dict[TrainingStage, dict[str, list[str]]] = {
    TrainingStage.PRETRAINING: {
        "sources": ["Wikipedia", "Reddit", "StackExchange", "S2ORC"],
        "format": "title-passage pairs + LLM-generated queries",
        "negatives": "in-batch + cross-batch",
    },
    TrainingStage.FINETUNING: {
        "sources": ["MS-MARCO", "Natural Questions", "SQuAD", "MIRACL", "Mr TyDi"],
        "format": "query-passage pairs with hard negatives",
        "negatives": "in-batch + 7 hard negatives per query",
    },
    TrainingStage.MULTITASK: {
        "sources": ["retrieval datasets + classification + clustering"],
        "format": "example-driven sampling (intraclass positive, interclass negative)",
        "negatives": "task-specific (no in-batch for non-retrieval)",
    },
}


def get_stage_config(stage: TrainingStage) -> StageConfig:
    """Get configuration for a training stage."""
    return STAGE_CONFIGS[stage]


@dataclass
class TrainingState:
    """Tracks current training state across stages."""

    current_stage: TrainingStage = TrainingStage.PRETRAINING
    global_step: int = 0
    stage_step: int = 0
    best_score: float = 0.0
    stages_completed: list[TrainingStage] = field(default_factory=list)

    def advance_stage(self) -> TrainingStage | None:
        """Move to the next training stage.

        Returns:
            Next stage or None if all complete
        """
        stages = list(TrainingStage)
        current_idx = stages.index(self.current_stage)
        self.stages_completed.append(self.current_stage)
        self.stage_step = 0

        if current_idx + 1 < len(stages):
            self.current_stage = stages[current_idx + 1]
            return self.current_stage
        return None
