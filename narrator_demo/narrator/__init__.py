# Narrator Package

"""
Narrator agent system for UI-friendly agent observability.

Components:
- schemas: Pydantic models for structured output
- forwarder_plugin: Lightweight plugin that captures and forwards events
- agent: Narrator agent that translates events to business-friendly language
- service: Separate FastAPI service for the narrator
"""

from .schemas import (
    StepUpdate,
    ValidationAttempt,
    DataExtractionResult,
    AgentReasoning,
    AgentActivityUpdate,
    EventType,
)
from .forwarder_plugin import EventForwarderPlugin
from .agent import narrator_agent

__all__ = [
    "StepUpdate",
    "ValidationAttempt",
    "DataExtractionResult",
    "AgentReasoning",
    "AgentActivityUpdate",
    "EventType",
    "EventForwarderPlugin",
    "narrator_agent",
]
