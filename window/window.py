from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class ReplaySource:
    generator: str
    fraction: float


@dataclass(frozen=True)
class Window:
    name: str
    current_generators: List[str]
    replay_generators: List[ReplaySource] = field(default_factory=list)
    # origin_datasets: Optional[List[str]] = None
