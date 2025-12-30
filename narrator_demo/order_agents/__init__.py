# Order Agents Package

"""
Demo multi-agent system for order processing.

Hierarchy:
- OrderProcessingAgent (Orchestrator)
  ├── ValidationAgent (Sub-Agent)
  │   ├── address_verify_tool
  │   ├── inventory_check_tool
  │   └── payment_validate_tool
  ├── FulfillmentAgent (Sub-Agent)
  │   ├── shipping_calculator_tool
  │   ├── warehouse_assign_tool
  │   └── LabelGeneratorAgent (Sub-Sub-Agent)
  └── NotificationAgent (Sub-Agent)
      ├── email_send_tool
      └── sms_send_tool
"""

from .agents import (
    order_processor,
    validation_agent,
    fulfillment_agent,
    notification_agent,
    label_generator_agent,
)
from .tools import (
    address_verify_tool,
    inventory_check_tool,
    payment_validate_tool,
    shipping_calculator_tool,
    warehouse_assign_tool,
    email_send_tool,
    sms_send_tool,
    generate_label_tool,
)

__all__ = [
    "order_processor",
    "validation_agent",
    "fulfillment_agent",
    "notification_agent",
    "label_generator_agent",
    "address_verify_tool",
    "inventory_check_tool",
    "payment_validate_tool",
    "shipping_calculator_tool",
    "warehouse_assign_tool",
    "email_send_tool",
    "sms_send_tool",
    "generate_label_tool",
]
