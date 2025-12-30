# narrator_demo/server.py

"""
Main server module that creates both the Core Agent app and Narrator app.

For production deployment, these should run as separate processes:
- Core Agent: uvicorn narrator_demo.server:core_app --port 8002
- Narrator:   uvicorn narrator_demo.server:narrator_app --port 8003

For testing/development, they can run in the same process with shared memory.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment
load_dotenv(Path(__file__).parent.parent / ".env")
print("Environment loaded from the path:", Path(__file__).parent.parent / ".env")
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure parent is in path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from ag_ui_adk_ext import (
    ExtendedADKAgent,
    ActivityRegistry,
    add_adk_fastapi_endpoint,
)

from .order_agents.agents import order_processor
from .narrator.forwarder_plugin import EventForwarderPlugin
from .narrator.service import create_narrator_app, get_shared_forwarder

logger = logging.getLogger(__name__)


def setup_activity_registry() -> ActivityRegistry:
    """Configure activity registry for tool status templates."""
    registry = ActivityRegistry()
    
    # Validation tools
    registry.register(
        "address_verify",
        running_template="Verifying shipping address: {street}, {city}...",
        completed_template="Address verified: {city}, {state}",
        failure_template="Address verification failed: {error}",
    )
    
    registry.register(
        "inventory_check",
        running_template="Checking inventory for {product_ids}...",
        completed_template="Inventory confirmed: all items available",
        failure_template="Inventory issue: {error}",
    )
    
    registry.register(
        "payment_validate",
        running_template="Authorizing payment of ${order_total}...",
        completed_template="Payment authorized: {authorization_code}",
        failure_template="Payment declined: {error}",
    )
    
    # Fulfillment tools
    registry.register(
        "shipping_calculator",
        running_template="Calculating {service_level} shipping to {destination_zip}...",
        completed_template="Shipping cost: ${shipping_cost} ({estimated_delivery_days} days)",
        failure_template="Shipping calculation failed: {error}",
    )
    
    registry.register(
        "warehouse_assign",
        running_template="Selecting optimal warehouse for {destination_zip}...",
        completed_template="Assigned: {warehouse_name}",
        failure_template="Warehouse assignment failed: {error}",
    )
    
    registry.register(
        "generate_label",
        running_template="Generating shipping label for {carrier}...",
        completed_template="Label created: {tracking_number}",
        failure_template="Label generation failed: {error}",
    )
    
    # Notification tools
    registry.register(
        "email_send",
        running_template="Sending confirmation email to {to_email}...",
        completed_template="Email sent: {subject}",
        failure_template="Email failed: {error}",
    )
    
    registry.register(
        "sms_send",
        running_template="Sending SMS to {to_phone}...",
        completed_template="SMS sent successfully",
        failure_template="SMS failed: {error}",
    )
    
    return registry


def create_core_app(
    forwarder: EventForwarderPlugin = None,
) -> FastAPI:
    """Create the Core Agent FastAPI application.
    
    Args:
        forwarder: EventForwarderPlugin to capture events
        
    Returns:
        FastAPI application with AG-UI endpoint
    """
    app = FastAPI(
        title="Order Processing Agent",
        description="Multi-agent order processing with narrator observability",
        version="1.0.0",
    )
    
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Setup activity registry
    activity_registry = setup_activity_registry()
    
    # Use shared forwarder for memory mode, or create new one
    plugin = forwarder or get_shared_forwarder()
    
    # Create extended agent with forwarder plugin
    agent = ExtendedADKAgent(
        adk_agent=order_processor,
        app_name="order_processor",
        activity_registry=activity_registry,
        plugins=[plugin],
        enable_resumability=True,
    )
    
    # Store forwarder in app state for access
    app.state.forwarder = plugin
    
    # Add AG-UI endpoint
    add_adk_fastapi_endpoint(app, agent, path="/api/order-agent")
    
    @app.get("/health")
    async def health():
        return {
            "status": "healthy",
            "agent": "order_processor",
            "forwarder_mode": plugin.mode,
            "forwarder_queue_size": plugin.queue_size,
        }
    
    @app.get("/")
    async def root():
        return {
            "service": "Order Processing Agent",
            "endpoint": "/api/order-agent",
            "narrator_port": 8003,
            "docs": "/docs",
        }
    
    logger.info("Core Agent app created with EventForwarderPlugin")
    
    return app


# Create apps for uvicorn
# Core app uses HTTP forwarder to send events to Narrator service
core_forwarder = EventForwarderPlugin(
    mode="http",
    http_url="http://localhost:8003/events"
)
core_app = create_core_app(forwarder=core_forwarder)

# Narrator app uses memory mode (receives events via HTTP endpoint which pushes to processor)
# It doesn't need a forwarder for *receiving*, but we pass one just in case
narrator_app = create_narrator_app(forwarder=None, batch_window_ms=300)


if __name__ == "__main__":
    import uvicorn
    import multiprocessing
    
    def run_core():
        """Run core agent on port 8002."""
        uvicorn.run(
            "narrator_demo.server:core_app",
            host="0.0.0.0",
            port=8002,
            reload=True,
        )
    
    def run_narrator():
        """Run narrator on port 8003."""
        uvicorn.run(
            "narrator_demo.server:narrator_app",
            host="0.0.0.0",
            port=8003,
            reload=True,
        )
    
    # For single-process testing, run both with shared memory forwarder
    print("Starting both Core Agent (8002) and Narrator (8003) in single process...")
    print("For production, run them as separate processes.")
    
    # Run core app (narrator will receive events via shared forwarder)
    uvicorn.run(core_app, host="0.0.0.0", port=8002)
