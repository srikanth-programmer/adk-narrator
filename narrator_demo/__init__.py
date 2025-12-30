# Narrator Demo Package

"""
Demonstration of the Narrator Agent pattern for multi-agent UI observability.

This package implements:
- OrderProcessingAgent: Complex multi-agent demo with nested sub-agents
- EventForwarderPlugin: Lightweight ADK plugin that captures and forwards events
- NarratorAgent: Separate service that translates events to UI-friendly structured output

Components are lazily imported to avoid circular dependencies.
"""

__version__ = "0.1.0"

__all__ = [
    "create_core_app",
    "create_narrator_app",
]


def create_core_app(*args, **kwargs):
    """Lazily create core agent app."""
    from .server import create_core_app as _create
    return _create(*args, **kwargs)


def create_narrator_app(*args, **kwargs):
    """Lazily create narrator app."""
    from .server import create_narrator_app as _create
    return _create(*args, **kwargs)
