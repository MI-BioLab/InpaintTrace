from dataclasses import dataclass, field
from typing import Callable, Dict, Any


@dataclass
class ComponentConfig:
    """
    Generic configuration wrapper for dynamically built components.

    This class standardizes how configurable objects are declared
    inside experiment configurations.

    Attributes:
        builder (Callable): A class constructor / factory function / callable object to build.

        kwargs (Dict[str, Any]): Keyword arguments forwarded to the builder.

    """

    builder: Callable
    kwargs: Dict[str, Any] = field(default_factory=dict)
