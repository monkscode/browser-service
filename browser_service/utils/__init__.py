"""
Utilities Module

Shared utility functions for the browser service including:
- Metrics recording
- Logging configuration
"""

from .logging_setup import setup_logging
from .metrics import record_workflow_metrics

__all__ = [
    "record_workflow_metrics",
    "setup_logging",
]
