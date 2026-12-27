from typing import Callable

from window.strategy.window_strategy import WindowStrategy
from window.window import ReplaySource, Window

ReplayFractionFn = Callable[[int, int], float]


class CurrentPeriodWithReplay(WindowStrategy):
    """
    Each window contains the current generator and optionally replay
    samples from previous generators.

    Replay fractions are computed using the provided replay policy.
    """

    def __init__(
        self,
        replay_fraction_fn: ReplayFractionFn | None = None,
    ):
        super().__init__()
        self.replay_fraction_fn = replay_fraction_fn

    def build(self, generators: list[str]) -> list[Window]:

        windows = []

        for i, generator in enumerate(generators):

            previous_generators = generators[:i]

            replay_generators = []

            if self.replay_fraction_fn is not None and previous_generators:

                n_replay = len(previous_generators)

                for replay_idx, replay_generator in enumerate(previous_generators):

                    fraction = self.replay_fraction_fn(
                        replay_idx,
                        n_replay,
                    )

                    replay_generators.append(
                        ReplaySource(
                            generator=replay_generator,
                            fraction=fraction,
                        )
                    )

            windows.append(
                Window(
                    name=f"w{i}",
                    current_generators=[self.real, generator],
                    replay_generators=replay_generators,
                )
            )

        return windows
