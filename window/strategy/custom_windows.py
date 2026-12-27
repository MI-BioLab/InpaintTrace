from collections.abc import Sequence

from window.strategy.window_strategy import WindowStrategy
from window.window import Window


class CustomWindows(WindowStrategy):
    """Use explicitly configured windows in order.

    Window definitions supply the generator labels directly. Include the empty
    generator label explicitly in any window that should use real images.
    """

    def __init__(self, windows: Sequence[Window]) -> None:
        super().__init__()
        self.windows = list(windows)

    def build(self, generators: list[str]) -> list[Window]:
        return self.windows.copy()
