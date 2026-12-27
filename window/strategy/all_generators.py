from window.strategy.window_strategy import WindowStrategy
from window.window import Window


class AllGenerators(WindowStrategy):
    """
    Single window containing every generator.
    """

    def build(self, generators: list[str]) -> list[Window]:
        unique_generators = [g for g in generators if g != self.real]

        return [
            Window(
                name="w0",
                current_generators=[self.real] + unique_generators,
            )
        ]
