from __future__ import annotations

from abc import ABC, abstractmethod

from src.document import Document


class Reader(ABC):
    @abstractmethod
    def load_data(self) -> Document:
        raise NotImplementedError
