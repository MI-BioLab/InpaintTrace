from typing import List
from window.window import Window


class WindowManager:
    """Enumerate the windows built by a strategy and expose their generator selections."""

    def __init__(self, windows: List[Window]) -> None:
        """
        Args:
            windows (List[Window]): Configuration of windows.
        """
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def iter(self):
        for i, w in enumerate(self.windows):
            yield {
                "index": i,
                "name": w.name,
                "current_generators": w.current_generators,
                "replay_generators": w.replay_generators,
            }
