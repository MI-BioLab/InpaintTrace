from window.strategy.window_strategy import WindowStrategy
from window.window import Window


class CurrentPeriod(WindowStrategy):
    """
    Each window is composed of only the current generator in the timeline.
    """

    def build(self, generators: list[str]) -> list[Window]:
        return [
            Window(name=f"w{i}", current_generators=[self.real, g])
            for i, g in enumerate(generators)
        ]
