from window.strategy.window_strategy import WindowStrategy
from window.window import Window


class NextPeriod(WindowStrategy):
    """
    Include real images and the next generator, using the final generator again
    in the last window.
    """

    def build(self, generators: list[str]) -> list[Window]:
        windows = []

        for i in range(len(generators)):
            if i < len(generators) - 1:
                g = generators[i + 1]
            else:
                g = generators[i]

            windows.append(Window(name=f"w{i}", current_generators=[self.real, g]))

        return windows
