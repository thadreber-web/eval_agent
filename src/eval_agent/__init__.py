"""eval-agent: Reliable AI agent evaluation harness on Inspect AI."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("eval-agent")
except PackageNotFoundError:  # pragma: no cover - fallback when running from uninstalled source tree
    __version__ = "0.1.0+dev"

__all__ = ["__version__"]
