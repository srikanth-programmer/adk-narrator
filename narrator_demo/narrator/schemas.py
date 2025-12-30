# narrator_demo/narrator/schemas.py

"""
Pydantic schemas for structured narrator output.

These schemas define the structured format that the UI expects,
ensuring consistent, machine-readable updates from the narrator.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Literal
from datetime import datetime
from enum import Enum


class EventType(str, Enum):
    """Types of events the narrator can report on."""
    AGENT_START = "agent_start"
    AGENT_END = "agent_end"
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"
    VALIDATION_ATTEMPT = "validation_attempt"
    VALIDATION_SUCCESS = "validation_success"
    VALIDATION_FAILURE = "validation_failure"
    DATA_EXTRACTION = "data_extraction"
    HANDOFF = "handoff"
    REASONING = "reasoning"
    ERROR = "error"


class StepUpdate(BaseModel):
    """Individual step change within an agent's execution."""
    
    agent_id: str = Field(description="Unique identifier for the agent")
    agent_name: str = Field(description="Human-readable name of the agent")
    step_type: Literal[
        "reasoning", 
        "tool_call", 
        "validation", 
        "extraction", 
        "completion",
        "handoff",
        "waiting"
    ] = Field(description="Type of step being performed")
    status: Literal[
        "started", 
        "in_progress", 
        "completed", 
        "failed", 
        "retrying"
    ] = Field(description="Current status of the step")
    business_context: str = Field(
        description="Human-readable explanation in business terms, e.g., 'Checking if items are in stock'"
    )
    technical_detail: Optional[str] = Field(
        default=None,
        description="Technical details (hidden by default in UI)"
    )
    timestamp: datetime = Field(default_factory=datetime.now)
    duration_ms: Optional[int] = Field(
        default=None,
        description="Duration in milliseconds (for completed steps)"
    )
    attempt_number: int = Field(
        default=1,
        description="Attempt number for retryable operations"
    )


class ValidationAttempt(BaseModel):
    """Record of a validation attempt, especially for retry tracking."""
    
    attempt: int = Field(description="Attempt number (1, 2, 3...)")
    validation_type: str = Field(
        description="What was being validated, e.g., 'address', 'payment'"
    )
    reasoning: str = Field(
        description="Why this validation was performed"
    )
    result: Literal["pass", "fail", "pending"] = Field(
        description="Outcome of this attempt"
    )
    error_message: Optional[str] = Field(
        default=None,
        description="Error message if validation failed"
    )
    resolution: Optional[str] = Field(
        default=None,
        description="How the issue was resolved (for retries that succeeded)"
    )
    timestamp: datetime = Field(default_factory=datetime.now)


class DataExtractionResult(BaseModel):
    """Structured display of data extracted during processing."""
    
    field_name: str = Field(description="Name of the extracted field")
    display_label: str = Field(description="User-friendly label for display")
    value: Any = Field(description="Extracted value")
    source: str = Field(description="Where this came from, e.g., 'user input', 'address verification'")
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0, le=1.0,
        description="Confidence score if applicable"
    )


class AgentReasoning(BaseModel):
    """Explanation of why an agent is taking a particular action."""
    
    agent_name: str = Field(description="Agent providing the reasoning")
    action_description: str = Field(
        description="What action is being taken, in business terms"
    )
    rationale: str = Field(
        description="Why this action is being taken"
    )
    context: str = Field(
        description="Relevant context that informed this decision"
    )
    alternatives_considered: Optional[List[str]] = Field(
        default=None,
        description="Other options that were considered"
    )


class AgentActivityUpdate(BaseModel):
    """Main schema streamed to UI for real-time updates.
    
    This is the primary output schema for the Narrator Agent,
    designed to give the UI everything needed for a rich display.
    """
    
    # Hierarchy tracking
    agent_hierarchy: str = Field(
        description="Current agent path, e.g., 'Order Processing > Validation > Address Check'"
    )
    active_agent: str = Field(
        description="Currently active agent name"
    )
    parent_agent: Optional[str] = Field(
        default=None,
        description="Parent agent if this is a sub-agent"
    )
    
    # Current activity
    current_step: StepUpdate = Field(
        description="Details of the current step"
    )
    
    # Context and reasoning
    business_context: str = Field(
        description="High-level explanation in plain business language"
    )
    reasoning: Optional[AgentReasoning] = Field(
        default=None,
        description="Detailed reasoning if available"
    )
    
    # Data display
    data_extracted: Dict[str, Any] = Field(
        default_factory=dict,
        description="Key data extracted during processing"
    )
    extraction_details: List[DataExtractionResult] = Field(
        default_factory=list,
        description="Detailed extraction results for display"
    )
    
    # Validation tracking
    validation_history: List[ValidationAttempt] = Field(
        default_factory=list,
        description="History of validation attempts"
    )
    
    # Progress tracking
    completed_tasks: List[str] = Field(
        default_factory=list,
        description="Tasks that have been completed"
    )
    upcoming_tasks: List[str] = Field(
        default_factory=list,
        description="Tasks remaining to be done"
    )
    overall_progress_percent: float = Field(
        ge=0.0, le=100.0,
        description="Overall progress percentage"
    )
    
    # Metadata
    timestamp: datetime = Field(default_factory=datetime.now)
    event_type: EventType = Field(
        description="Type of event being reported"
    )
    
    class Config:
        """Pydantic config for JSON serialization."""
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class NarratorContext(BaseModel):
    """Context passed to the narrator for awareness of the full system.
    
    This contains information about agent instructions, hierarchy,
    and prior context so the narrator can produce informed output.
    """
    
    # Agent metadata
    agent_hierarchy: Dict[str, Dict[str, Any]] = Field(
        description="Map of agent names to their metadata (instructions, tools, sub-agents)"
    )
    
    # Current execution context
    current_agent: str = Field(description="Currently executing agent")
    previous_events: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Previously processed events for context"
    )
    
    # Task awareness
    task_description: Optional[str] = Field(
        default=None,
        description="High-level description of what's being accomplished"
    )
    expected_workflow: List[str] = Field(
        default_factory=list,
        description="Expected sequence of agents/steps"
    )
    
    # Session state
    session_state: Dict[str, Any] = Field(
        default_factory=dict,
        description="Current session state for context"
    )
