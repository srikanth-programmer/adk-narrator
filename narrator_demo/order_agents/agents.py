# narrator_demo/order_agents/agents.py

"""
Multi-agent hierarchy for order processing demo.

Demonstrates nested sub-agents for the narrator pattern:
- OrderProcessingAgent (Orchestrator)
  ├── ValidationAgent (Sub-Agent)
  ├── FulfillmentAgent (Sub-Agent)
  │   └── LabelGeneratorAgent (Sub-Sub-Agent)
  └── NotificationAgent (Sub-Agent)
"""

from google.adk import Agent

from .tools import (
    address_verify_tool,
    inventory_check_tool,
    payment_validate_tool,
    shipping_calculator_tool,
    warehouse_assign_tool,
    generate_label_tool,
    email_send_tool,
    sms_send_tool,
)


# --- Sub-Sub-Agent: Label Generator ---
label_generator_agent = Agent(
    name="label_generator",
    model="gemini-2.0-flash",
    description="Generates shipping labels for packages",
    instruction="""You are the Label Generator Agent. Your role is to create shipping labels.

CAPABILITIES:
- Generate shipping labels with tracking numbers
- Support multiple carriers and formats

PROCESS:
1. Receive package and address details from the Fulfillment Agent
2. Generate label with proper barcode and tracking info
3. Return label URL and tracking number

Always confirm label generation was successful before returning.""",
    tools=[generate_label_tool],
)


# --- Sub-Agent: Validation ---
validation_agent = Agent(
    name="validation_agent",
    model="gemini-2.0-flash",
    description="Validates order details including address, inventory, and payment",
    instruction="""You are the Validation Agent. Your role is to validate all aspects of an order.

CAPABILITIES:
- Verify shipping addresses using address_verify
- Check product inventory using inventory_check  
- Validate payment information using payment_validate

VALIDATION WORKFLOW:
1. First verify the shipping address
   - If address validation fails, attempt to normalize and retry ONCE
   - Report any address issues clearly
2. Check inventory for all products
   - Report which items are available/unavailable
3. Validate payment authorization
   - Ensure payment is authorized for the order total

IMPORTANT: You must complete ALL validations. If any step fails after retry, 
report the failure clearly with the reason.

Return a summary with:
- address_valid: true/false
- inventory_available: true/false  
- payment_authorized: true/false
- overall_valid: true (only if ALL checks pass)""",
    tools=[
        address_verify_tool,
        inventory_check_tool,
        payment_validate_tool,
    ],
)


# --- Sub-Agent: Fulfillment ---
fulfillment_agent = Agent(
    name="fulfillment_agent",
    model="gemini-2.0-flash",
    description="Handles order fulfillment including shipping and label generation",
    instruction="""You are the Fulfillment Agent. Your role is to fulfill validated orders.

CAPABILITIES:
- Calculate shipping costs using shipping_calculator
- Assign optimal warehouse using warehouse_assign
- Delegate label generation to Label Generator sub-agent

FULFILLMENT WORKFLOW:
1. Calculate shipping based on destination and package details
2. Assign the order to the optimal warehouse
3. Delegate to Label Generator to create shipping label
4. Compile fulfillment summary

Return a summary with:
- shipping_cost: amount
- warehouse_assigned: warehouse ID
- tracking_number: from label
- estimated_delivery: date

Always optimize for the customer's preferred shipping speed.""",
    tools=[
        shipping_calculator_tool,
        warehouse_assign_tool,
    ],
    sub_agents=[label_generator_agent],
)


# --- Sub-Agent: Notification ---
notification_agent = Agent(
    name="notification_agent",
    model="gemini-2.0-flash",
    description="Sends order notifications via email and SMS",
    instruction="""You are the Notification Agent. Your role is to keep customers informed.

CAPABILITIES:
- Send emails using email_send
- Send SMS messages using sms_send

NOTIFICATION WORKFLOW:
1. Send order confirmation email with:
   - Order summary
   - Tracking number
   - Estimated delivery date
2. Send SMS notification with tracking info (if phone provided)

TEMPLATES:
- order_confirmation: For initial order confirmation
- shipping_update: For shipping status updates
- delivery_complete: When order is delivered

Always confirm all notifications were sent successfully.""",
    tools=[
        email_send_tool,
        sms_send_tool,
    ],
)


# --- Main Orchestrator Agent ---
order_processor = Agent(
    name="order_processing_agent",
    model="gemini-2.0-flash",
    description="Main orchestrator for end-to-end order processing",
    instruction="""You are the Order Processing Agent - the main orchestrator for handling customer orders.

YOUR ROLE:
You coordinate the entire order lifecycle by delegating to specialized sub-agents.

SUB-AGENTS AVAILABLE:
1. validation_agent - Validates address, inventory, and payment
2. fulfillment_agent - Handles shipping, warehouse assignment, and label generation
3. notification_agent - Sends email and SMS notifications

ORDER PROCESSING WORKFLOW:

STEP 1: VALIDATION PHASE
- Extract order details from user message
- Delegate to validation_agent to verify:
  * Shipping address (may need normalization/retry)
  * Product inventory
  * Payment authorization
- If validation fails, report the issue and stop

STEP 2: FULFILLMENT PHASE  
- If validation passes, delegate to fulfillment_agent
- Get shipping cost, warehouse assignment, and tracking number
- The fulfillment agent will use its sub-agent for labels

STEP 3: NOTIFICATION PHASE
- Delegate to notification_agent to inform the customer
- Send confirmation email with tracking info
- Send SMS if phone number available

FINAL RESPONSE:
Provide a complete order summary including:
- Order ID and status
- Validation results
- Shipping details and tracking
- Notifications sent
- Any issues encountered

Always be transparent about each step and any retries or issues.""",
    sub_agents=[
        validation_agent,
        fulfillment_agent,
        notification_agent,
    ],
)


# Export all agents
__all__ = [
    "order_processor",
    "validation_agent",
    "fulfillment_agent",
    "notification_agent",
    "label_generator_agent",
]
