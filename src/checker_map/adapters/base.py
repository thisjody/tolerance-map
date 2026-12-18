"""The adapter protocol: one checker, wrapped as three functions."""
from typing import Any, Protocol


class Adapter(Protocol):
    name: str

    def generate(self, spec: dict) -> Any:
        """Build the checker's input for one test spec."""

    def reference(self, inp: Any) -> Any:
        """A correct output for `inp`; it must pass `check`."""

    def check(self, inp: Any, out: Any) -> tuple[bool, str]:
        """The checker's verdict and message, unchanged."""
