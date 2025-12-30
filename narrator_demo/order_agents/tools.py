# narrator_demo/order_agents/tools.py

"""
Simulated tools for the order processing demo.

These tools demonstrate various scenarios:
- address_verify: May fail on first attempt (simulates validation retry)
- inventory_check: Always succeeds
- payment_validate: Simulates payment processing
- shipping_calculator: Calculates shipping costs
- warehouse_assign: Assigns nearest warehouse
- email_send: Sends notification emails
- sms_send: Sends SMS notifications
- generate_label: Generates shipping labels
"""

from google.adk.tools import FunctionTool
from typing import Dict, Any
import random
import time
from datetime import datetime


# --- Validation Agent Tools ---

def address_verify(
    street: str,
    city: str,
    state: str,
    zip_code: str,
    country: str = "USA"
) -> Dict[str, Any]:
    """
    Verify and normalize a shipping address.
    
    This tool may fail on first attempt for addresses containing 'Fake St' or '999'
    to demonstrate the retry/validation failure pattern in the narrator.
    
    Args:
        street: Street address
        city: City name
        state: State/Province
        zip_code: ZIP/Postal code
        country: Country (default: USA)
    
    Returns:
        Verification result with normalized address
    """
    # Simulate validation delay
    time.sleep(0.3)
    
    # Simulate failure for demo purposes
    if "fake" in street.lower() or "999" in street:
        # Check if this is a retry by looking for normalized format
        if "normalized:" not in street.lower():
            return {
                "success": False,
                "error": "Address validation failed: Invalid street format detected",
                "suggestion": "Please verify the street address or use a normalized format",
                "attempt_info": {
                    "original_street": street,
                    "timestamp": datetime.now().isoformat()
                }
            }
    
    # Success case
    return {
        "success": True,
        "normalized_address": {
            "street": street.title(),
            "city": city.title(),
            "state": state.upper(),
            "zip_code": zip_code,
            "country": country.upper()
        },
        "validation_score": 0.95,
        "address_type": "residential",
        "delivery_notes": "Standard delivery available"
    }


address_verify_tool = FunctionTool(func=address_verify)


def inventory_check(
    product_ids: list[str],
    quantities: list[int],
    warehouse_preference: str = "auto"
) -> Dict[str, Any]:
    """
    Check inventory availability for products.
    
    Args:
        product_ids: List of product IDs to check
        quantities: Corresponding quantities needed
        warehouse_preference: Preferred warehouse or 'auto' for nearest
    
    Returns:
        Inventory status for each product
    """
    time.sleep(0.2)
    
    results = []
    all_available = True
    
    for pid, qty in zip(product_ids, quantities):
        # Simulate inventory data
        available_qty = random.randint(qty, qty + 50)
        in_stock = available_qty >= qty
        
        results.append({
            "product_id": pid,
            "requested_qty": qty,
            "available_qty": available_qty,
            "in_stock": in_stock,
            "warehouse": f"WH-{random.choice(['EAST', 'WEST', 'CENTRAL'])}"
        })
        
        if not in_stock:
            all_available = False
    
    return {
        "success": True,
        "all_available": all_available,
        "items": results,
        "estimated_ship_date": "2024-12-30" if all_available else "2025-01-05"
    }


inventory_check_tool = FunctionTool(func=inventory_check)


def payment_validate(
    order_total: float,
    payment_method: str,
    payment_token: str,
    billing_zip: str
) -> Dict[str, Any]:
    """
    Validate payment information and authorize the transaction.
    
    Args:
        order_total: Total order amount
        payment_method: Payment method (credit_card, paypal, etc.)
        payment_token: Tokenized payment info
        billing_zip: Billing ZIP code for verification
    
    Returns:
        Payment authorization result
    """
    time.sleep(0.4)  # Simulate payment gateway delay
    
    # Always succeed for demo (except for specific test cases)
    if payment_token == "FAIL_TOKEN":
        return {
            "success": False,
            "error": "Payment declined: Insufficient funds",
            "decline_code": "NSF",
            "suggested_action": "Try a different payment method"
        }
    
    return {
        "success": True,
        "authorization_code": f"AUTH-{random.randint(100000, 999999)}",
        "amount_authorized": order_total,
        "payment_method": payment_method,
        "avs_result": "Match" if billing_zip else "Not Checked",
        "fraud_score": round(random.uniform(0.0, 0.2), 2)
    }


payment_validate_tool = FunctionTool(func=payment_validate)


# --- Fulfillment Agent Tools ---

def shipping_calculator(
    origin_zip: str,
    destination_zip: str,
    weight_lbs: float,
    dimensions: Dict[str, float],
    service_level: str = "standard"
) -> Dict[str, Any]:
    """
    Calculate shipping costs and delivery estimates.
    
    Args:
        origin_zip: Origin warehouse ZIP
        destination_zip: Destination ZIP code
        weight_lbs: Package weight in pounds
        dimensions: Package dimensions (length, width, height in inches)
        service_level: Shipping speed (standard, express, overnight)
    
    Returns:
        Shipping options with costs and delivery dates
    """
    time.sleep(0.2)
    
    # Calculate dimensional weight
    dim_weight = (dimensions.get("length", 10) * 
                  dimensions.get("width", 10) * 
                  dimensions.get("height", 10)) / 139
    
    billable_weight = max(weight_lbs, dim_weight)
    
    # Base rates by service level
    rates = {
        "standard": {"base": 5.99, "per_lb": 0.50, "days": 5},
        "express": {"base": 12.99, "per_lb": 0.85, "days": 2},
        "overnight": {"base": 24.99, "per_lb": 1.25, "days": 1}
    }
    
    rate = rates.get(service_level, rates["standard"])
    total_cost = rate["base"] + (billable_weight * rate["per_lb"])
    
    return {
        "success": True,
        "service_level": service_level,
        "billable_weight_lbs": round(billable_weight, 2),
        "shipping_cost": round(total_cost, 2),
        "estimated_delivery_days": rate["days"],
        "carrier": "FastShip Inc.",
        "tracking_available": True
    }


shipping_calculator_tool = FunctionTool(func=shipping_calculator)


def warehouse_assign(
    destination_zip: str,
    product_ids: list[str],
    priority: str = "cost"
) -> Dict[str, Any]:
    """
    Assign the optimal warehouse for order fulfillment.
    
    Args:
        destination_zip: Customer destination ZIP
        product_ids: Products to be shipped
        priority: Optimization priority (cost, speed, availability)
    
    Returns:
        Warehouse assignment with routing info
    """
    time.sleep(0.15)
    
    warehouses = {
        "WH-EAST": {"zip": "10001", "name": "New York DC", "capacity": 0.75},
        "WH-WEST": {"zip": "90210", "name": "Los Angeles DC", "capacity": 0.60},
        "WH-CENTRAL": {"zip": "60601", "name": "Chicago DC", "capacity": 0.85}
    }
    
    # Simple logic: pick based on destination region
    dest_first_digit = destination_zip[0] if destination_zip else "5"
    
    if dest_first_digit in "012":
        selected = "WH-EAST"
    elif dest_first_digit in "789":
        selected = "WH-WEST"
    else:
        selected = "WH-CENTRAL"
    
    wh = warehouses[selected]
    
    return {
        "success": True,
        "assigned_warehouse": selected,
        "warehouse_name": wh["name"],
        "warehouse_zip": wh["zip"],
        "current_capacity": wh["capacity"],
        "pick_priority": "high" if priority == "speed" else "normal",
        "estimated_pick_time_hours": 2 if priority == "speed" else 6
    }


warehouse_assign_tool = FunctionTool(func=warehouse_assign)


# --- Label Generator Sub-Agent Tool ---

def generate_label(
    carrier: str,
    tracking_number: str,
    from_address: Dict[str, str],
    to_address: Dict[str, str],
    weight_lbs: float,
    service_level: str
) -> Dict[str, Any]:
    """
    Generate a shipping label for the package.
    
    Args:
        carrier: Shipping carrier
        tracking_number: Assigned tracking number
        from_address: Origin address
        to_address: Destination address
        weight_lbs: Package weight
        service_level: Shipping service level
    
    Returns:
        Label generation result with PDF/ZPL data
    """
    time.sleep(0.25)
    
    label_id = f"LBL-{random.randint(1000000, 9999999)}"
    
    return {
        "success": True,
        "label_id": label_id,
        "tracking_number": tracking_number or f"TRK-{random.randint(10000000, 99999999)}",
        "format": "PDF",
        "label_url": f"https://labels.example.com/{label_id}.pdf",
        "zpl_data": "[ZPL LABEL DATA WOULD BE HERE]",
        "carrier": carrier,
        "barcode_type": "Code128"
    }


generate_label_tool = FunctionTool(func=generate_label)


# --- Notification Agent Tools ---

def email_send(
    to_email: str,
    subject: str,
    template: str,
    template_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Send an email notification.
    
    Args:
        to_email: Recipient email address
        subject: Email subject line
        template: Email template name
        template_data: Data to populate template
    
    Returns:
        Email sending result
    """
    time.sleep(0.1)
    
    return {
        "success": True,
        "message_id": f"EMAIL-{random.randint(100000, 999999)}",
        "to": to_email,
        "subject": subject,
        "template_used": template,
        "sent_at": datetime.now().isoformat(),
        "status": "delivered"
    }


email_send_tool = FunctionTool(func=email_send)


def sms_send(
    to_phone: str,
    message: str,
    priority: str = "normal"
) -> Dict[str, Any]:
    """
    Send an SMS notification.
    
    Args:
        to_phone: Recipient phone number
        message: SMS message content
        priority: Message priority (normal, high)
    
    Returns:
        SMS sending result
    """
    time.sleep(0.1)
    
    return {
        "success": True,
        "message_id": f"SMS-{random.randint(100000, 999999)}",
        "to": to_phone,
        "message_length": len(message),
        "segments": (len(message) // 160) + 1,
        "sent_at": datetime.now().isoformat(),
        "status": "sent"
    }


sms_send_tool = FunctionTool(func=sms_send)
