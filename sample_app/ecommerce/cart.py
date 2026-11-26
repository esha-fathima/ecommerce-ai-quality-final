def calculate_cart_total(items):
    total = 0.0
    for price, quantity in items:
        if price < 0 or quantity < 0:
            raise ValueError("Price and quantity must be non-negative")
        total += price * quantity
    return round(total, 2)
