# narrator_demo/narrator/service.py

"""
Separate Narrator Service that runs in its own process.

This service:
1. Consumes events from the forwarder (via Redis, memory, or SSE)
2. Batches events for efficient LLM calls
3. Runs the Narrator Agent to translate events
4. Emits structured AG-UI Activity Events to the UI

Runs on a different port than the core agent for complete separation.
"""

import asyncio
import logging
from typing import List, Dict, Any, Optional, AsyncGenerator
from datetime import datetime
import json

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from .schemas import AgentActivityUpdate, EventType, NarratorContext
from .forwarder_plugin import EventForwarderPlugin, CapturedEvent
from .agent import narrate_events, AGENT_HIERARCHY_METADATA

logger = logging.getLogger(__name__)


class NarratorEventProcessor:
    """Processes forwarded events and generates UI updates.
    
    Handles:
    - Event batching (configurable window)
    - Context accumulation
    - Narrator agent invocation
    - Activity event emission
    """
    
    def __init__(
        self,
        batch_window_ms: int = 300,
        max_batch_size: int = 10,
        forwarder: Optional[EventForwarderPlugin] = None,
    ):
        """Initialize the processor.
        
        Args:
            batch_window_ms: Time to wait for batching events
            max_batch_size: Maximum events to batch before processing
            forwarder: EventForwarderPlugin instance (for memory mode)
        """
        self.batch_window_ms = batch_window_ms
        self.max_batch_size = max_batch_size
        self.forwarder = forwarder
        
        # Event accumulator
        self._event_buffer: List[Dict[str, Any]] = []
        self._last_batch_time: datetime = datetime.now()
        
        # Context tracking
        self._context = NarratorContext(
            agent_hierarchy=AGENT_HIERARCHY_METADATA,
            current_agent="order_processing_agent",
            expected_workflow=[
                "Address Verification",
                "Inventory Check",
                "Payment Authorization",
                "Shipping Calculation",
                "Warehouse Assignment",
                "Label Generation",
                "Email Notification",
                "SMS Notification",
            ],
        )
        
        # Subscribers for SSE
        self._subscribers: List[asyncio.Queue] = []
    
    async def add_event(self, event: CapturedEvent) -> None:
        """Add an event to the buffer."""
        self._event_buffer.append(event.to_dict())
        
        # Check if we should process immediately
        should_process = (
            len(self._event_buffer) >= self.max_batch_size or
            event.event_type in ["agent_end", "tool_end"] and event.tool_error
        )
        
        if should_process:
            await self._process_batch()
    
    async def _process_batch(self) -> None:
        """Process the current event batch through the narrator."""
        if not self._event_buffer:
            return
        
        # Take events from buffer
        events = self._event_buffer.copy()
        self._event_buffer.clear()
        self._last_batch_time = datetime.now()
        
        try:
            # Generate UI update
            update = await narrate_events(events, self._context)
            
            # Update context with completed events
            self._context.previous_events.extend(events)
            if events:
                last_event = events[-1]
                if last_event.get("agent_name"):
                    self._context.current_agent = last_event["agent_name"]
            
            # Broadcast to subscribers
            await self._broadcast(update)
            
        except Exception as e:
            logger.error(f"Error processing batch: {e}")
    
    async def _broadcast(self, update: AgentActivityUpdate) -> None:
        """Broadcast update to all SSE subscribers."""
        for queue in self._subscribers:
            try:
                await queue.put(update)
            except Exception as e:
                logger.warning(f"Failed to broadcast to subscriber: {e}")
    
    def subscribe(self) -> asyncio.Queue:
        """Subscribe to narrator updates."""
        queue = asyncio.Queue()
        self._subscribers.append(queue)
        return queue
    
    def unsubscribe(self, queue: asyncio.Queue) -> None:
        """Unsubscribe from narrator updates."""
        if queue in self._subscribers:
            self._subscribers.remove(queue)
    
    async def run_batch_processor(self) -> None:
        """Background task that periodically flushes the event buffer."""
        while True:
            await asyncio.sleep(self.batch_window_ms / 1000)
            
            # Check if we have events waiting
            time_since_last = (datetime.now() - self._last_batch_time).total_seconds() * 1000
            
            if self._event_buffer and time_since_last >= self.batch_window_ms:
                await self._process_batch()
    
    async def run_event_consumer(self) -> None:
        """Background task that consumes events from the forwarder."""
        if not self.forwarder:
            logger.warning("No forwarder configured, event consumer not running")
            return
        
        while True:
            events = await self.forwarder.get_events(timeout=0.1)
            for event in events:
                await self.add_event(event)


def create_narrator_app(
    forwarder: Optional[EventForwarderPlugin] = None,
    batch_window_ms: int = 300,
) -> FastAPI:
    """Create the narrator service FastAPI app.
    
    Args:
        forwarder: EventForwarderPlugin for memory mode
        batch_window_ms: Batching window in milliseconds
        
    Returns:
        FastAPI application
    """
    app = FastAPI(
        title="Narrator Service",
        description="Translates agent events to UI-friendly structured output",
        version="1.0.0",
    )
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Create processor
    processor = NarratorEventProcessor(
        batch_window_ms=batch_window_ms,
        forwarder=forwarder,
    )
    
    @app.on_event("startup")
    async def startup():
        """Start background tasks."""
        # Start batch processor
        asyncio.create_task(processor.run_batch_processor())
        
        # Start event consumer if forwarder is configured
        if forwarder:
            asyncio.create_task(processor.run_event_consumer())
        
        logger.info("Narrator service started")
    
    @app.get("/health")
    async def health():
        """Health check endpoint."""
        return {
            "status": "healthy",
            "service": "narrator",
            "subscribers": len(processor._subscribers),
            "buffered_events": len(processor._event_buffer),
        }
    
    @app.get("/stream")
    async def stream_updates(request: Request):
        """SSE endpoint for streaming narrator updates to UI.
        
        Use this endpoint to receive real-time AgentActivityUpdate events.
        """
        async def event_generator() -> AsyncGenerator[str, None]:
            queue = processor.subscribe()
            try:
                while True:
                    # Check for client disconnect
                    if await request.is_disconnected():
                        break
                    
                    try:
                        update = await asyncio.wait_for(queue.get(), timeout=30.0)
                        
                        # Format as SSE event
                        event_data = {
                            "type": "ACTIVITY_SNAPSHOT",
                            "messageId": f"narrator-{datetime.now().timestamp()}",
                            "activityType": "NARRATOR",
                            "content": update.model_dump(mode="json"),
                        }
                        
                        yield f"data: {json.dumps(event_data)}\n\n"
                        
                    except asyncio.TimeoutError:
                        # Send keepalive
                        yield f": keepalive\n\n"
                        
            finally:
                processor.unsubscribe(queue)
        
        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
    
    @app.post("/events")
    async def receive_event(event: Dict[str, Any]):
        """Receive events from external sources (webhook mode).
        
        Use this if the core agent sends events via HTTP instead of Redis.
        """
        captured = CapturedEvent(
            event_type=event.get("event_type", "unknown"),
            timestamp=datetime.fromisoformat(event.get("timestamp", datetime.now().isoformat())),
            agent_name=event.get("agent_name"),
            tool_name=event.get("tool_name"),
            tool_args=event.get("tool_args"),
            tool_result=event.get("tool_result"),
            tool_error=event.get("tool_error"),
            metadata=event.get("metadata", {}),
        )
        
        await processor.add_event(captured)
        
        return {"status": "received"}
    
    return app


# Shared forwarder for memory mode (used when both apps run in same process for testing)
_shared_forwarder: Optional[EventForwarderPlugin] = None


def get_shared_forwarder() -> EventForwarderPlugin:
    """Get or create the shared forwarder for memory mode."""
    global _shared_forwarder
    if _shared_forwarder is None:
        _shared_forwarder = EventForwarderPlugin(mode="memory")
    return _shared_forwarder
