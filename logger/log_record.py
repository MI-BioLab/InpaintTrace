from dataclasses import dataclass
from typing import Dict, Literal, Optional


@dataclass
class LogRecord:
    split: Literal["train", "eval"]
    window: int
    epoch: Optional[int]
    step: int
    metrics: Dict[str, float]
    evaluation_dataset: Optional[str] = None
    evaluation_window: Optional[int] = None
