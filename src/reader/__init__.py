from __future__ import annotations

from abc import ABC, abstractmethod
from io import StringIO

from src.document.v1 import Document


class Reader(ABC):
    @abstractmethod
    def load_data(self) -> StringIO:
        raise NotImplementedError
