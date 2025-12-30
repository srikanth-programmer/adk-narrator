# narrator_demo/narrator/agent.py

"""
Narrator Agent that translates technical events to UI-friendly structured output.

Uses Gemini 2.0 Flash Lite for low-latency responses, with structured output
enforcement via Pydantic schemas.
"""

from google.adk import Agent
from typing import List, Dict, Any, Optional
import logging
import os
from google.genai import Client

from .schemas import (
    AgentActivityUpdate,
    NarratorContext,
    StepUpdate,
    ValidationAttempt,
    EventType,
)

logger = logging.getLogger(__name__)


# Agent hierarchy metadata for context awareness
AGENT_HIERARCHY_METADATA = {
    "order_processing_agent": {
        "display_name": "Order Processing",
        "description": "Main orchestrator for end-to-end order processing",
        "business_function": "Coordinates validation, fulfillment, and notifications",
        "sub_agents": ["validation_agent", "fulfillment_agent", "notification_agent"],
    },
    "validation_agent": {
        "display_name": "Order Validation",
        "description": "Validates address, inventory, and payment",
        "business_function": "Ensures order details are correct and payment is authorized",
        "parent": "order_processing_agent",
        "tools": ["address_verify", "inventory_check", "payment_validate"],
    },
    "fulfillment_agent": {
        "display_name": "Order Fulfillment",
        "description": "Handles shipping and warehouse assignment",
        "business_function": "Prepares order for shipping from optimal warehouse",
        "parent": "order_processing_agent",
        "sub_agents": ["label_generator"],
        "tools": ["shipping_calculator", "warehouse_assign"],
    },
    "label_generator": {
        "display_name": "Label Generation",
        "description": "Generates shipping labels",
        "business_function": "Creates shipping label with tracking number",
        "parent": "fulfillment_agent",
        "tools": ["generate_label"],
    },
    "notification_agent": {
        "display_name": "Customer Notifications",
        "description": "Sends order notifications",
        "business_function": "Keeps customer informed via email and SMS",
        "parent": "order_processing_agent",
        "tools": ["email_send", "sms_send"],
    },
}

# Tool to business context mapping
TOOL_BUSINESS_CONTEXT = {
    "address_verify": {
        "running": "Verifying shipping address",
        "completed": "Address verified successfully",
        "failed": "Address verification failed",
    },
    "inventory_check": {
        "running": "Checking product availability",
        "completed": "All items are in stock",
        "failed": "Some items are unavailable",
    },
    "payment_validate": {
        "running": "Processing payment authorization",
        "completed": "Payment authorized",
        "failed": "Payment declined",
    },
    "shipping_calculator": {
        "running": "Calculating shipping costs",
        "completed": "Shipping costs calculated",
        "failed": "Unable to calculate shipping",
    },
    "warehouse_assign": {
        "running": "Assigning optimal warehouse",
        "completed": "Warehouse assigned for fulfillment",
        "failed": "Warehouse assignment failed",
    },
    "generate_label": {
        "running": "Generating shipping label",
        "completed": "Shipping label created with tracking number",
        "failed": "Label generation failed",
    },
    "email_send": {
        "running": "Sending confirmation email",
        "completed": "Confirmation email sent",
        "failed": "Email delivery failed",
    },
    "sms_send": {
        "running": "Sending SMS notification",
        "completed": "SMS notification sent",
        "failed": "SMS delivery failed",
    },
}


# Narrator Agent using Gemini Flash Lite for low latency
narrator_agent = Agent(
    name="ui_narrator",
    model="gemini-2.0-flash-lite",  # Low latency model as requested
    description="Translates agent events into business-friendly UI updates",
    instruction="""You are a UI Narrator Agent. Your job is to provide a transparent, detailed view of the agent's reasoning and validation process.

    Unlike a simple status updater, you must explain the "WHY" and "HOW" behind the agent's actions. The user wants to see the agent's internal logic, data validation steps, and decision-making process.

    CONTEXT AWARENESS:
    You receive events from a multi-agent order processing system with this hierarchy:
    - Order Processing Agent (main orchestrator)
      - Validation Agent (address, inventory, payment)
      - Fulfillment Agent (shipping, warehouse)
        - Label Generator Agent (creates shipping labels)
      - Notification Agent (email, SMS)

    YOUR TASK:
    Convert raw events into structured AgentActivityUpdate objects that expose the agent's intelligence.

    TRANSLATION RULES:

    1. AGENT REASONING:
       - When an agent starts, explain its specific goal and strategy.
       - Don't just say "Starting validation". Say "Validation Agent starting: Will verify address format, check inventory levels for [items], and authorize payment of $[amount]."

    2. DATA VALIDATION (CRITICAL):
       - When data is validated (address, inventory, payment), SHOW THE DATA.
       - Explain the validation logic. E.g., "Validating address: '123 Main St'. Checking for valid street number, city/state match, and zip code format."
       - If validation fails, explain exactly why. "Address rejected: Street number '999' indicates a test address."
       - If retrying, explain the strategy. "Attempting normalization: converting 'St' to 'Street' and retrying."

    3. TOOL EXECUTION:
       - Show the inputs being sent to tools.
       - Show the specific results returned.
       - Explain how the tool result influences the next step.

    4. PROGRESS TRACKING:
       - Track completed vs upcoming tasks
       - Calculate overall progress percentage
       - Show current position in workflow

    OUTPUT FORMAT:
    Your response MUST be a valid AgentActivityUpdate JSON with:
    - agent_hierarchy: Current agent path
    - active_agent: Currently active agent name
    - current_step: StepUpdate with status, business_context, and TECHNICAL_DETAIL
    - business_context: High-level summary
    - reasoning: AgentReasoning object with detailed rationale (populate this!)
    - data_extracted: Key-value pairs of important data
    - validation_history: List of validation attempts with detailed reasoning
    - completed_tasks: List of completed steps
    - upcoming_tasks: List of remaining steps
    - overall_progress_percent: 0-100

    TONE:
    - Analytical and transparent
    - Reveal the "brain" of the agent
    - Use data-rich explanations
    - Mimic the core agent's internal monologue""",
    output_schema=AgentActivityUpdate,
    output_key="ui_update",
)


def get_agent_hierarchy_path(agent_name: str) -> str:
    """Build the hierarchy path string for an agent."""
    path_parts = []
    current = agent_name
    
    while current:
        meta = AGENT_HIERARCHY_METADATA.get(current, {})
        display_name = meta.get("display_name", current)
        path_parts.insert(0, display_name)
        current = meta.get("parent")
    
    return " > ".join(path_parts)


def get_tool_business_context(tool_name: str, status: str) -> str:
    """Get business-friendly context for a tool operation."""
    tool_contexts = TOOL_BUSINESS_CONTEXT.get(tool_name, {})
    return tool_contexts.get(status, f"Processing {tool_name}")


def build_narrator_prompt(events: List[Dict[str, Any]], context: Optional[NarratorContext] = None) -> str:
    """Build the prompt for the narrator agent from a batch of events.
    
    Args:
        events: List of captured events to narrate
        context: Optional context about the agent system
        
    Returns:
        Formatted prompt string
    """
    prompt_parts = []
    
    # Add context header
    prompt_parts.append("=== EVENTS TO NARRATE ===\n")
    
    # Add each event
    for i, event in enumerate(events, 1):
        event_type = event.get("event_type", "unknown")
        timestamp = event.get("timestamp", "")
        
        prompt_parts.append(f"\n--- Event {i}: {event_type} ({timestamp}) ---")
        
        if event_type == "agent_start":
            agent_name = event.get("agent_name", "unknown")
            hierarchy = event.get("metadata", {}).get("hierarchy", agent_name)
            prompt_parts.append(f"Agent Starting: {agent_name}")
            prompt_parts.append(f"Hierarchy: {hierarchy}")
            if event.get("agent_instructions"):
                prompt_parts.append(f"Instructions summary: {event['agent_instructions'][:200]}...")
        
        elif event_type == "agent_end":
            agent_name = event.get("agent_name", "unknown")
            duration = event.get("duration_ms", 0)
            prompt_parts.append(f"Agent Completed: {agent_name} ({duration}ms)")
        
        elif event_type == "tool_start":
            tool_name = event.get("tool_name", "unknown")
            agent = event.get("agent_name", "unknown")
            args = event.get("tool_args", {})
            prompt_parts.append(f"Tool Starting: {tool_name}")
            prompt_parts.append(f"Called by: {agent}")
            prompt_parts.append(f"Arguments: {args}")
        
        elif event_type == "tool_end":
            tool_name = event.get("tool_name", "unknown")
            success = event.get("metadata", {}).get("success", True)
            duration = event.get("duration_ms", 0)
            result = event.get("tool_result", {})
            error = event.get("tool_error")
            
            prompt_parts.append(f"Tool Completed: {tool_name} ({duration}ms)")
            prompt_parts.append(f"Success: {success}")
            if error:
                prompt_parts.append(f"Error: {error}")
            else:
                # Summarize result
                if isinstance(result, dict):
                    # Include ALL result fields for transparency
                    prompt_parts.append(f"Result Data: {result}")
                else:
                    prompt_parts.append(f"Result: {result}")
    
    # Add context about what's expected next
    if context:
        prompt_parts.append("\n=== WORKFLOW CONTEXT ===")
        prompt_parts.append(f"Expected workflow: {context.expected_workflow}")
        prompt_parts.append(f"Completed so far: {[e['tool_name'] or e['agent_name'] for e in events if e['event_type'].endswith('_end')]}")
    
    prompt_parts.append("\n=== YOUR TASK ===")
    prompt_parts.append("Generate an AgentActivityUpdate JSON for the UI based on these events.")
    
    return "\n".join(prompt_parts)


async def narrate_events(
    events: List[Dict[str, Any]],
    context: Optional[NarratorContext] = None
) -> AgentActivityUpdate:
    """Run the narrator agent on a batch of events.
    
    Args:
        events: List of captured events to narrate
        context: Optional context about the agent system
        
    Returns:
        Structured AgentActivityUpdate for the UI
    """
    # Create prompt
    prompt = build_narrator_prompt(events, context)
    
    try:
        # Use Google GenAI Client directly for stateless generation
        # This ensures we get high-quality reasoning from the model
        client = Client(
            vertexai=True,
            project=os.getenv("GOOGLE_CLOUD_PROJECT"),
            location=os.getenv("GOOGLE_CLOUD_LOCATION")
        )
        
        response = client.models.generate_content(
            model=narrator_agent.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": AgentActivityUpdate,
                "system_instruction": narrator_agent.instruction,
            }
        )
        
        if response.parsed:
            return response.parsed
        else:
            logger.warning("Failed to parse narrator response, falling back to default")
            
    except Exception as e:
        logger.error(f"Narrator LLM error: {e}")
        # Fallback to default logic below
    
    # Create a default response based on events (fallback)
    if not events:
        return AgentActivityUpdate(
            agent_hierarchy="Order Processing",
            active_agent="order_processing_agent",
            current_step=StepUpdate(
                agent_id="order_processing_agent",
                agent_name="Order Processing",
                step_type="waiting",
                status="started",
                business_context="Ready to process orders",
            ),
            business_context="System ready",
            overall_progress_percent=0.0,
            event_type=EventType.AGENT_START,
        )
    
    # Fallback logic for when LLM fails
    latest = events[-1]
    event_type = latest.get("event_type", "unknown")
    agent_name = latest.get("agent_name", "order_processing_agent")
    tool_name = latest.get("tool_name")
    hierarchy = get_agent_hierarchy_path(agent_name)
    
    status = "started" if event_type.endswith("_start") else "completed"
    if latest.get("tool_error"):
        status = "failed"
        
    business_ctx = f"Processing event: {event_type}"
    if tool_name:
        business_ctx = get_tool_business_context(
            tool_name, 
            "running" if status == "started" else ("failed" if status == "failed" else "completed")
        )
        
    return AgentActivityUpdate(
        agent_hierarchy=hierarchy,
        active_agent=agent_name,
        current_step=StepUpdate(
            agent_id=agent_name,
            agent_name=agent_name,
            step_type="reasoning",
            status=status,
            business_context=business_ctx,
        ),
        business_context=business_ctx,
        overall_progress_percent=50.0,
        event_type=EventType.REASONING,
    )
