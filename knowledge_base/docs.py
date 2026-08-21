"""
Flipkart-style policy knowledge base -- 12 short documents (2-4 sentences each).
Each is a standalone parent document; Part 3's chunker splits these sentence-wise
while keeping a chunk -> parent document_id mapping.
"""

DOCUMENTS = [
    {
        "id": "doc_apparel_returns",
        "title": "Apparel Return Window",
        "text": (
            "Apparel items purchased on Flipkart can be returned within 14 days of delivery. "
            "The item must be unused, unwashed, and returned with all original tags attached. "
            "Refunds are issued after the returned item passes a quality check at the warehouse."
        ),
    },
    {
        "id": "doc_footwear_returns",
        "title": "Footwear Return Window",
        "text": (
            "Footwear can be returned within 10 days of delivery if the shoes are unworn and in "
            "original packaging. Signs of outdoor wear will void eligibility for a size-exchange "
            "or refund. Footwear from clearance sales carries a shorter 5-day return window."
        ),
    },
    {
        "id": "doc_electronics_returns",
        "title": "Electronics Return Window",
        "text": (
            "Electronics such as phones, laptops, and headphones have a 7-day replacement-only "
            "window for manufacturing defects. Electronics are not eligible for a no-questions-asked "
            "return once the box has been opened, unless the item is confirmed defective."
        ),
    },
    {
        "id": "doc_home_returns",
        "title": "Home & Furniture Return Window",
        "text": (
            "Home and furniture items can be returned within 10 days of delivery. Large furniture "
            "requires a reverse-pickup appointment rather than customer drop-off. Assembled furniture "
            "that has been used is only eligible for return if structurally defective."
        ),
    },
    {
        "id": "doc_beauty_returns",
        "title": "Beauty Product Return Policy",
        "text": (
            "Beauty and personal care products are non-returnable once opened, for hygiene reasons. "
            "Unopened, sealed beauty products can be returned within 7 days of delivery. Damaged or "
            "leaking products on arrival are eligible for immediate replacement."
        ),
    },
    {
        "id": "doc_cod_refunds",
        "title": "Cash on Delivery Refund Timeline",
        "text": (
            "For Cash on Delivery orders, refunds are issued as a bank transfer to the account "
            "provided by the customer. COD refunds typically take 7-10 business days to process "
            "after the returned item is received at the warehouse."
        ),
    },
    {
        "id": "doc_prepaid_refunds",
        "title": "Prepaid Refund Timeline",
        "text": (
            "For prepaid orders (card, UPI, or wallet), refunds are credited back to the original "
            "payment method within 3-5 business days of the return being approved. Wallet refunds "
            "are typically the fastest, often reflecting within 24 hours."
        ),
    },
    {
        "id": "doc_delivery_sla",
        "title": "Delivery SLA",
        "text": (
            "Standard delivery timelines range from 2 to 7 business days depending on the delivery "
            "pin code. Metro cities typically receive orders within 2-3 days, while remote pin codes "
            "may take up to 7 days. Delays are communicated proactively via SMS and app notification."
        ),
    },
    {
        "id": "doc_reverse_pickup",
        "title": "Reverse Pickup Eligibility",
        "text": (
            "Reverse pickup is available in serviceable pin codes for most categories; customers in "
            "non-serviceable areas must self-ship the item and upload the courier receipt. Reverse "
            "pickup is scheduled automatically once a return request is approved."
        ),
    },
    {
        "id": "doc_category_specific_rules",
        "title": "Category-Specific Return Rules",
        "text": (
            "Innerwear, swimwear, and personal grooming devices are non-returnable for hygiene "
            "reasons. Books and stationery are returnable within 7 days only if damaged in transit. "
            "Grocery and perishable items are not eligible for return once delivered."
        ),
    },
    {
        "id": "doc_damaged_wrong_item",
        "title": "Damaged or Wrong Item Received",
        "text": (
            "If a customer receives a damaged, defective, or wrong item, they can request a "
            "replacement or refund within 3 days of delivery regardless of the category's normal "
            "return window. Photo evidence of the damage speeds up approval significantly."
        ),
    },
    {
        "id": "doc_order_cancellation",
        "title": "Order Cancellation Policy",
        "text": (
            "Orders can be cancelled free of charge any time before they are shipped. Once an order "
            "has been shipped, it can no longer be cancelled and must instead go through the standard "
            "return process after delivery. Prepaid cancellations are refunded within 3-5 business days."
        ),
    },
]
