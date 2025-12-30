# narrator_demo/narrator/forwarder_plugin.py

"""
Lightweight event forwarder plugin for the core agent.

This plugin runs in the core agent's process but performs NO LLM processing.
It simply captures agent/tool/model events and forwards them to an external
queue (Redis, in-memory, or SSE) where the separate Narrator service consumes them.

This design ensures:
1. Core agent is not slowed down by narration logic
2. Narrator can run in a completely separate process
3. Events are captured without modifying core agent code
"""

from typing import Any, Dict, Optional, Callable, List
from datetime import datetime
import json
import asyncio
import logging
from dataclasses import dataclass, field

# Try to import ADK plugin base
try:
    from google.adk.plugins import BasePlugin
    HAS_PLUGINS = True
except ImportError:
    HAS_PLUGINS = False
    BasePlugin = object  # Fallback for type hints

logger = logging.getLogger(__name__)


@dataclass
class CapturedEvent:
    """Represents a captured event from the core agent."""
    
    event_type: str  # agent_start, agent_end, tool_start, tool_end, model_start, model_end
    timestamp: datetime = field(default_factory=datetime.now)
    agent_name: Optional[str] = None
    agent_instructions: Optional[str] = None
    parent_agent: Optional[str] = None
    tool_name: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    tool_result: Optional[Any] = None
    tool_error: Optional[str] = None
    model_input: Optional[str] = None
    model_output: Optional[str] = None
    duration_ms: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for queue transmission."""
        return {
            "event_type": self.event_type,
            "timestamp": self.timestamp.isoformat(),
            "agent_name": self.agent_name,
            "agent_instructions": self.agent_instructions,
            "parent_agent": self.parent_agent,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "tool_result": self.tool_result,
            "tool_error": self.tool_error,
            "model_input": self.model_input,
            "model_output": self.model_output,
            "duration_ms": self.duration_ms,
            "metadata": self.metadata,
        }


class EventForwarderPlugin(BasePlugin if HAS_PLUGINS else object):
    """Lightweight plugin that captures and forwards events to narrator service.
    
    This plugin is designed to be as lightweight as possible:
    - No LLM calls
    - No heavy processing
    - Just capture and forward to a queue
    
    Example usage:
        ```python
        # In-memory mode (for single-process testing)
        forwarder = EventForwarderPlugin(mode="memory")
        
        # Redis mode (for production with separate narrator service)
        forwarder = EventForwarderPlugin(
            mode="redis",
            redis_url="redis://localhost:6379",
            stream_key="narrator:events"
        )
        
        # Add to agent via App
        from google.adk.apps.app import App
        app = App(
            name="order_processor",
            root_agent=order_processor,
            plugins=[forwarder]
        )
        ```
    """
    
    # Plugin name (required by ADK BasePlugin)
    name: str = "event_forwarder"
    
    def __init__(
        self,
        mode: str = "memory",  # "memory", "redis", "http", or "callback"
        redis_url: Optional[str] = None,
        http_url: Optional[str] = None,  # URL for http mode
        stream_key: str = "narrator:events",
        callback: Optional[Callable[[CapturedEvent], None]] = None,
        max_queue_size: int = 1000,
        include_instructions: bool = True,
        include_model_content: bool = False,  # Privacy: don't log full LLM content by default
        name: str = "event_forwarder",  # Plugin name
    ):
        """Initialize the event forwarder.
        
        Args:
            mode: Queue mode - "memory", "redis", "http", or "callback"
            redis_url: Redis connection URL (required if mode="redis")
            http_url: HTTP endpoint URL (required if mode="http")
            stream_key: Redis stream key for events
            callback: Custom callback function (used if mode="callback")
            max_queue_size: Maximum events to queue before dropping
            include_instructions: Include agent instructions in events
            include_model_content: Include full model input/output (privacy consideration)
            name: Plugin name for identification
        """
        self.name = name
        self.mode = mode
        self.redis_url = redis_url
        self.http_url = http_url
        self.stream_key = stream_key
        self.callback = callback
        self.max_queue_size = max_queue_size
        self.include_instructions = include_instructions
        self.include_model_content = include_model_content
        
        # In-memory queue for "memory" mode
        self._event_queue: asyncio.Queue = asyncio.Queue(maxsize=max_queue_size)
        
        # Tracking for duration calculations
        self._start_times: Dict[str, datetime] = {}
        
        # Agent hierarchy tracking
        self._agent_stack: List[str] = []
        
        # Redis client (lazy initialization)
        self._redis = None
        
        # HTTP client session (lazy initialization)
        self._http_session = None
        
        logger.info(f"EventForwarderPlugin initialized in '{mode}' mode")
        print(f"DEBUG: EventForwarderPlugin initialized in '{mode}' mode with http_url={http_url}")
    
    def _get_redis(self):
        """Lazy initialization of Redis client."""
        if self._redis is None and self.mode == "redis":
            try:
                import redis.asyncio as redis
                self._redis = redis.from_url(self.redis_url)
                logger.info(f"Connected to Redis at {self.redis_url}")
            except ImportError:
                logger.error("redis package not installed. Run: pip install redis")
                raise
        return self._redis

    async def _get_http_session(self):
        """Lazy initialization of HTTP session."""
        if self._http_session is None and self.mode == "http":
            try:
                import aiohttp
                self._http_session = aiohttp.ClientSession()
                logger.info("Initialized HTTP session for event forwarding")
            except ImportError:
                logger.error("aiohttp package not installed. Run: pip install aiohttp")
                raise
        return self._http_session
    
    async def _forward_event(self, event: CapturedEvent) -> None:
        """Forward event to the configured destination."""
        try:
            if self.mode == "memory":
                try:
                    self._event_queue.put_nowait(event)
                except asyncio.QueueFull:
                    logger.warning("Event queue full, dropping event")
            
            elif self.mode == "redis":
                redis_client = self._get_redis()
                await redis_client.xadd(
                    self.stream_key,
                    {"data": json.dumps(event.to_dict())}
                )
            
            elif self.mode == "http":
                session = await self._get_http_session()
                if session and self.http_url:
                    async with session.post(self.http_url, json=event.to_dict()) as resp:
                        if resp.status >= 400:
                            logger.warning(f"Failed to forward event via HTTP: {resp.status}")
            
            elif self.mode == "callback" and self.callback:
                self.callback(event)
            
            logger.debug(f"Forwarded event: {event.event_type} - {event.agent_name or event.tool_name}")
        
        except Exception as e:
            logger.error(f"Failed to forward event: {e}")
    
    def _sync_forward_event(self, event: CapturedEvent) -> None:
        """Synchronous wrapper for event forwarding.
        
        This is needed because ADK callbacks may be called in sync context.
        """
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.create_task(self._forward_event(event))
            else:
                loop.run_until_complete(self._forward_event(event))
        except RuntimeError:
            # No event loop, use simple sync approach for memory/callback modes
            if self.mode == "memory":
                try:
                    self._event_queue.put_nowait(event)
                except asyncio.QueueFull:
                    logger.warning("Event queue full, dropping event")
            elif self.mode == "callback" and self.callback:
                self.callback(event)
    
    # --- ADK Plugin Callbacks ---
    
    async def before_agent_callback(
        self,
        *,
        agent: Any,
        callback_context: Any,
    ) -> None:
        """Called before an agent starts processing."""
        agent_name = getattr(agent, "name", str(agent))
        print(f"DEBUG: before_agent_callback called for agent: {agent_name}")
        
        # Track agent stack for hierarchy
        parent = self._agent_stack[-1] if self._agent_stack else None
        self._agent_stack.append(agent_name)
        
        # Track start time for duration calculation
        self._start_times[f"agent:{agent_name}"] = datetime.now()
        
        event = CapturedEvent(
            event_type="agent_start",
            agent_name=agent_name,
            parent_agent=parent,
            agent_instructions=(
                getattr(agent, "instruction", None) 
                if self.include_instructions else None
            ),
            metadata={
                "hierarchy": " > ".join(self._agent_stack),
                "sub_agents": [
                    getattr(sa, "name", str(sa)) 
                    for sa in getattr(agent, "sub_agents", []) or []
                ],
                "tools": [
                    getattr(t, "name", str(t)) 
                    for t in getattr(agent, "tools", []) or []
                ],
            }
        )
        
        await self._forward_event(event)
    
    async def after_agent_callback(
        self,
        *,
        agent: Any,
        callback_context: Any,
    ) -> None:
        """Called after an agent finishes processing."""
        agent_name = getattr(agent, "name", str(agent))
        
        # Calculate duration
        start_key = f"agent:{agent_name}"
        duration_ms = None
        if start_key in self._start_times:
            duration = datetime.now() - self._start_times.pop(start_key)
            duration_ms = int(duration.total_seconds() * 1000)
        
        # Pop from agent stack
        if self._agent_stack and self._agent_stack[-1] == agent_name:
            self._agent_stack.pop()
        
        parent = self._agent_stack[-1] if self._agent_stack else None
        
        event = CapturedEvent(
            event_type="agent_end",
            agent_name=agent_name,
            parent_agent=parent,
            duration_ms=duration_ms,
            metadata={
                "hierarchy": " > ".join(self._agent_stack + [agent_name]),
            }
        )
        
        await self._forward_event(event)
    
    async def before_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: Dict[str, Any],
        tool_context: Any,
    ) -> None:
        """Called before a tool is executed."""
        tool_name = getattr(tool, "name", str(tool))
        current_agent = self._agent_stack[-1] if self._agent_stack else "unknown"
        
        # Track start time
        self._start_times[f"tool:{tool_name}"] = datetime.now()
        
        event = CapturedEvent(
            event_type="tool_start",
            tool_name=tool_name,
            tool_args=tool_args,
            agent_name=current_agent,
            metadata={
                "hierarchy": " > ".join(self._agent_stack),
            }
        )
        
        await self._forward_event(event)
    
    async def after_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: Dict[str, Any],
        tool_context: Any,
        result: Any,
    ) -> None:
        """Called after a tool finishes execution."""
        tool_name = getattr(tool, "name", str(tool))
        current_agent = self._agent_stack[-1] if self._agent_stack else "unknown"
        
        # Calculate duration
        start_key = f"tool:{tool_name}"
        duration_ms = None
        if start_key in self._start_times:
            duration = datetime.now() - self._start_times.pop(start_key)
            duration_ms = int(duration.total_seconds() * 1000)
        
        # Check for error in response
        tool_error = None
        tool_result = result
        if isinstance(result, dict):
            if not result.get("success", True):
                tool_error = result.get("error", "Unknown error")
        
        event = CapturedEvent(
            event_type="tool_end",
            tool_name=tool_name,
            tool_args=tool_args,
            tool_result=tool_result,
            tool_error=tool_error,
            agent_name=current_agent,
            duration_ms=duration_ms,
            metadata={
                "hierarchy": " > ".join(self._agent_stack),
                "success": tool_error is None,
            }
        )
        
        await self._forward_event(event)
    
    async def before_model_callback(
        self,
        *,
        callback_context: Any,
        llm_request: Any,
    ) -> None:
        """Called before an LLM call."""
        current_agent = self._agent_stack[-1] if self._agent_stack else "unknown"
        
        self._start_times["model"] = datetime.now()
        
        event = CapturedEvent(
            event_type="model_start",
            agent_name=current_agent,
            model_input=(
                str(llm_request)[:1000] if self.include_model_content else "[content hidden]"
            ),
            metadata={}
        )
        
        await self._forward_event(event)
    
    async def after_model_callback(
        self,
        *,
        callback_context: Any,
        llm_response: Any,
    ) -> None:
        """Called after an LLM call completes."""
        current_agent = self._agent_stack[-1] if self._agent_stack else "unknown"
        
        # Calculate duration
        duration_ms = None
        if "model" in self._start_times:
            duration = datetime.now() - self._start_times.pop("model")
            duration_ms = int(duration.total_seconds() * 1000)
        
        event = CapturedEvent(
            event_type="model_end",
            agent_name=current_agent,
            model_output=(
                str(llm_response)[:1000] if self.include_model_content else "[content hidden]"
            ),
            duration_ms=duration_ms,
            metadata={}
        )
        
        await self._forward_event(event)
    
    # --- Queue Access Methods ---
    
    async def get_events(self, timeout: float = 0.5) -> List[CapturedEvent]:
        """Get events from the in-memory queue (for memory mode).
        
        Args:
            timeout: How long to wait for events
            
        Returns:
            List of captured events
        """
        events = []
        try:
            while True:
                event = await asyncio.wait_for(
                    self._event_queue.get(),
                    timeout=timeout
                )
                events.append(event)
        except asyncio.TimeoutError:
            pass
        return events
    
    def get_events_nowait(self) -> List[CapturedEvent]:
        """Get all available events without waiting."""
        events = []
        while not self._event_queue.empty():
            try:
                events.append(self._event_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return events
    
    @property
    def queue_size(self) -> int:
        """Current number of events in the queue."""
        return self._event_queue.qsize()
