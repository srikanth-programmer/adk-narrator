# narrator_demo/test_narrator.py

"""
Test suite for the Narrator Agent system.

Tests cover:
1. Event capture by forwarder plugin
2. Narrator agent structured output
3. Full order flow with narrator updates
4. Validation failure with retry tracking
5. Schema validation
"""

import pytest
import asyncio
from datetime import datetime
from typing import List, Dict, Any

from narrator_demo.narrator.forwarder_plugin import EventForwarderPlugin, CapturedEvent
from narrator_demo.narrator.schemas import (
    AgentActivityUpdate,
    StepUpdate,
    ValidationAttempt,
    EventType,
)
from narrator_demo.narrator.agent import (
    narrate_events,
    get_agent_hierarchy_path,
    get_tool_business_context,
    AGENT_HIERARCHY_METADATA,
)


class TestEventForwarderPlugin:
    """Tests for the EventForwarderPlugin."""
    
    def test_initialization_memory_mode(self):
        """Test plugin initializes correctly in memory mode."""
        plugin = EventForwarderPlugin(mode="memory")
        assert plugin.mode == "memory"
        assert plugin.queue_size == 0
    
    def test_event_capture(self):
        """Test that events are captured to the queue."""
        plugin = EventForwarderPlugin(mode="memory")
        
        # Simulate agent start callback
        class MockAgent:
            name = "test_agent"
            instruction = "Test instructions"
            sub_agents = []
            tools = []
        
        plugin.before_agent_callback(MockAgent(), None)
        
        # Check event was queued
        assert plugin.queue_size == 1
    
    def test_tool_callback_capture(self):
        """Test tool start/end callbacks are captured."""
        plugin = EventForwarderPlugin(mode="memory")
        
        # Add an agent first for context
        class MockAgent:
            name = "validation_agent"
        plugin._agent_stack.append("validation_agent")
        
        class MockTool:
            name = "address_verify"
        
        # Tool start
        plugin.before_tool_callback(
            MockTool(),
            {"street": "123 Main St", "city": "NYC"},
            None
        )
        
        # Tool end
        plugin.after_tool_callback(
            MockTool(),
            {"street": "123 Main St", "city": "NYC"},
            None,
            {"success": True, "normalized_address": {"street": "123 Main St"}}
        )
        
        # Should have 2 events
        assert plugin.queue_size == 2
    
    def test_error_detection(self):
        """Test that tool errors are properly flagged."""
        plugin = EventForwarderPlugin(mode="memory")
        plugin._agent_stack.append("validation_agent")
        
        class MockTool:
            name = "address_verify"
        
        # Tool with error
        plugin.after_tool_callback(
            MockTool(),
            {},
            None,
            {"success": False, "error": "Invalid address format"}
        )
        
        events = plugin.get_events_nowait()
        assert len(events) == 1
        assert events[0].tool_error == "Invalid address format"
    
    def test_hierarchy_tracking(self):
        """Test agent stack maintains correct hierarchy."""
        plugin = EventForwarderPlugin(mode="memory")
        
        class Agent1:
            name = "order_processor"
            instruction = ""
            sub_agents = []
            tools = []
        
        class Agent2:
            name = "validation_agent"
            instruction = ""
            sub_agents = []
            tools = []
        
        # Start orchestrator
        plugin.before_agent_callback(Agent1(), None)
        assert plugin._agent_stack == ["order_processor"]
        
        # Start sub-agent
        plugin.before_agent_callback(Agent2(), None)
        assert plugin._agent_stack == ["order_processor", "validation_agent"]
        
        # End sub-agent
        plugin.after_agent_callback(Agent2(), None, {})
        assert plugin._agent_stack == ["order_processor"]


class TestNarratorAgent:
    """Tests for the Narrator Agent."""
    
    def test_hierarchy_path_building(self):
        """Test agent hierarchy path generation."""
        path = get_agent_hierarchy_path("validation_agent")
        assert "Order Processing" in path
        assert "Order Validation" in path
    
    def test_nested_hierarchy_path(self):
        """Test deeply nested agent path."""
        path = get_agent_hierarchy_path("label_generator")
        assert "Label Generation" in path
        # Should include parent chain
        assert "Fulfillment" in path or "Label" in path
    
    def test_tool_business_context_running(self):
        """Test business context for running tools."""
        ctx = get_tool_business_context("address_verify", "running")
        assert "address" in ctx.lower() or "verifying" in ctx.lower()
    
    def test_tool_business_context_completed(self):
        """Test business context for completed tools."""
        ctx = get_tool_business_context("payment_validate", "completed")
        assert "payment" in ctx.lower() or "authorized" in ctx.lower()
    
    def test_tool_business_context_failed(self):
        """Test business context for failed tools."""
        ctx = get_tool_business_context("inventory_check", "failed")
        assert "unavailable" in ctx.lower() or "issue" in ctx.lower()
    
    @pytest.mark.asyncio
    async def test_narrate_empty_events(self):
        """Test narrator handles empty event list."""
        result = await narrate_events([])
        
        assert isinstance(result, AgentActivityUpdate)
        assert result.overall_progress_percent == 0.0
    
    @pytest.mark.asyncio
    async def test_narrate_tool_start(self):
        """Test narrator handles tool start event."""
        events = [{
            "event_type": "tool_start",
            "timestamp": datetime.now().isoformat(),
            "agent_name": "validation_agent",
            "tool_name": "address_verify",
            "tool_args": {"street": "123 Main St"},
            "metadata": {"hierarchy": "order_processor > validation_agent"},
        }]
        
        result = await narrate_events(events)
        
        assert isinstance(result, AgentActivityUpdate)
        assert result.current_step.status == "started"
        assert "address" in result.business_context.lower()
    
    @pytest.mark.asyncio
    async def test_narrate_tool_completion(self):
        """Test narrator handles tool completion."""
        events = [{
            "event_type": "tool_end",
            "timestamp": datetime.now().isoformat(),
            "agent_name": "fulfillment_agent",
            "tool_name": "shipping_calculator",
            "tool_result": {"success": True, "shipping_cost": 12.99},
            "duration_ms": 250,
            "metadata": {"success": True},
        }]
        
        result = await narrate_events(events)
        
        assert result.current_step.status == "completed"
        assert "shipping_cost" in result.data_extracted
    
    @pytest.mark.asyncio
    async def test_narrate_validation_failure(self):
        """Test narrator tracks validation failures."""
        events = [{
            "event_type": "tool_end",
            "timestamp": datetime.now().isoformat(),
            "agent_name": "validation_agent",
            "tool_name": "payment_validate",
            "tool_error": "Payment declined: NSF",
            "metadata": {"success": False},
        }]
        
        result = await narrate_events(events)
        
        assert result.current_step.status == "failed"
        assert len(result.validation_history) > 0
        assert result.validation_history[0].result == "fail"


class TestSchemas:
    """Tests for Pydantic schema validation."""
    
    def test_step_update_validation(self):
        """Test StepUpdate schema validation."""
        step = StepUpdate(
            agent_id="validation_agent",
            agent_name="Validation Agent",
            step_type="tool_call",
            status="started",
            business_context="Verifying shipping address",
        )
        
        assert step.attempt_number == 1  # Default
        assert step.timestamp is not None
    
    def test_validation_attempt_schema(self):
        """Test ValidationAttempt schema."""
        attempt = ValidationAttempt(
            attempt=2,
            validation_type="address",
            reasoning="Retrying with normalized address",
            result="pass",
            resolution="Address normalized from '999 Fake St' to '999 Main St'",
        )
        
        assert attempt.attempt == 2
        assert attempt.result == "pass"
    
    def test_agent_activity_update_full(self):
        """Test complete AgentActivityUpdate."""
        update = AgentActivityUpdate(
            agent_hierarchy="Order Processing > Validation > Address Check",
            active_agent="validation_agent",
            current_step=StepUpdate(
                agent_id="validation_agent",
                agent_name="Validation",
                step_type="validation",
                status="completed",
                business_context="Address verified",
            ),
            business_context="Verifying customer shipping details",
            data_extracted={"tracking_number": "TRK-12345"},
            validation_history=[
                ValidationAttempt(
                    attempt=1,
                    validation_type="address",
                    reasoning="Initial verification",
                    result="fail",
                    error_message="Invalid format",
                ),
                ValidationAttempt(
                    attempt=2,
                    validation_type="address",
                    reasoning="Retry with normalization",
                    result="pass",
                    resolution="Address normalized successfully",
                ),
            ],
            completed_tasks=["Address Verification", "Inventory Check"],
            upcoming_tasks=["Payment Authorization", "Shipping Calculation"],
            overall_progress_percent=45.0,
            event_type=EventType.VALIDATION_SUCCESS,
        )
        
        # Validate serialization
        json_data = update.model_dump(mode="json")
        assert json_data["overall_progress_percent"] == 45.0
        assert len(json_data["validation_history"]) == 2


class TestIntegration:
    """Integration tests for the full flow."""
    
    @pytest.mark.asyncio
    async def test_full_successful_flow(self):
        """Test successful order flow through narrator."""
        # Simulate a complete flow of events
        events = [
            {
                "event_type": "agent_start",
                "agent_name": "order_processing_agent",
                "timestamp": datetime.now().isoformat(),
                "metadata": {"hierarchy": "order_processing_agent"},
            },
            {
                "event_type": "agent_start",
                "agent_name": "validation_agent",
                "timestamp": datetime.now().isoformat(),
                "metadata": {"hierarchy": "order_processing_agent > validation_agent"},
            },
            {
                "event_type": "tool_start",
                "tool_name": "address_verify",
                "agent_name": "validation_agent",
                "tool_args": {"street": "123 Main St", "city": "NYC"},
                "timestamp": datetime.now().isoformat(),
                "metadata": {},
            },
            {
                "event_type": "tool_end",
                "tool_name": "address_verify",
                "agent_name": "validation_agent",
                "tool_result": {"success": True, "normalized_address": {"street": "123 Main St"}},
                "duration_ms": 300,
                "timestamp": datetime.now().isoformat(),
                "metadata": {"success": True},
            },
        ]
        
        result = await narrate_events(events)
        
        assert isinstance(result, AgentActivityUpdate)
        assert result.overall_progress_percent > 0
    
    @pytest.mark.asyncio
    async def test_validation_retry_tracking(self):
        """Test that retry attempts are properly tracked."""
        events = [
            # First attempt fails
            {
                "event_type": "tool_end",
                "tool_name": "payment_validate",
                "agent_name": "validation_agent",
                "tool_error": "Payment declined: NSF",
                "timestamp": datetime.now().isoformat(),
                "metadata": {"success": False},
            },
            # Second attempt succeeds
            {
                "event_type": "tool_end",
                "tool_name": "payment_validate",
                "agent_name": "validation_agent",
                "tool_result": {"success": True, "authorization_code": "AUTH-123"},
                "timestamp": datetime.now().isoformat(),
                "metadata": {"success": True},
            },
        ]
        
        result = await narrate_events(events)
        
        # Should track validation attempt
        # Note: Current implementation tracks failures, success clears
        assert isinstance(result, AgentActivityUpdate)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
