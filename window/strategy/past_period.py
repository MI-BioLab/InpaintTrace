from window.window import Window
from window.strategy.window_strategy import WindowStrategy


class PastPeriod(WindowStrategy):
    """
    Each window is composed of generators up to the current one in the timeline.
    """

    def build(self, generators: list[str]) -> list[Window]:
        windows = []
        acc = []

        for i, g in enumerate(generators):
            acc.append(g)
            windows.append(Window(name=f"w{i}", current_generators=[self.real] + acc))

        return windows
