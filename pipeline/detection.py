"""Reserved interface for a future detector."""
from typing import Protocol

class Detector(Protocol):
    def __call__(self, requirement: str) -> str | None: ...
