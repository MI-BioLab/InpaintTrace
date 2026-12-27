from window.strategy.window_strategy import WindowStrategy
from window.window import Window


class WholePeriod(WindowStrategy):
    """
    Each window is composed of all generators up to the next one in the timeline.
    """

    def build(self, generators: list[str]) -> list[Window]:
        if not generators:
            return []

        windows = []
        acc = [generators[0]]

        for i in range(len(generators)):
            if i < len(generators) - 1:
                acc.append(generators[i + 1])
            windows.append(Window(name=f"w{i}", current_generators=[self.real] + acc))

        return windows
