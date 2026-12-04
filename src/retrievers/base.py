"""Common retriever interface so each reproduced paper is interchangeable."""
from __future__ import annotations

from abc import ABC, abstractmethod

from src.common.data import Passage


class BaseRetriever(ABC):
    @abstractmethod
    def index(self, corpus: list[Passage]) -> None:
        """Build/load any offline index over the corpus."""

    @abstractmethod
    def retrieve(self, question: str, top_k: int = 10) -> list[int]:
        """Return passage ids (pids) ranked most-relevant first."""
