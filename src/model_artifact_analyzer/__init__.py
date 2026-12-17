"""Static analysis of machine learning model artifacts.

Decides whether loading a pickle-based model file would execute code, by
abstract interpretation of the pickle virtual machine. The artifact is never
deserialized and nothing it names is ever imported.
"""

from __future__ import annotations

from .analyzer import Analyzer, Limits
from .findings import Finding, Report, Severity, Verdict
from .policy import Policy

__version__ = "0.1.0"

__all__ = [
    "Analyzer",
    "Finding",
    "Limits",
    "Policy",
    "Report",
    "Severity",
    "Verdict",
    "__version__",
]
