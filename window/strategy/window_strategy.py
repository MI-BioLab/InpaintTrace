from abc import ABC, abstractmethod

from window.window import Window


class WindowStrategy(ABC):
    """
    Define a general strategy for generators included in each window.
    """

    def __init__(self):
        self.real = ""

    @abstractmethod
    def build(self, generators: list[str]) -> list[Window]:
        pass
