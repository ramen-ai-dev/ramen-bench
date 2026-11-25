"""ramen bench: a domain-agnostic boundary benchmark harness for ramen ai governed agents.

Importing this package loads no model provider SDK. Provider adapters load only
when a comparison run asks for them.
"""

from __future__ import annotations

from ._version import __version__

__all__ = ["__version__"]
