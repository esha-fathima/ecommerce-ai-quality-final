import pytest
from sample_app.ecommerce.cart import calculate_cart_total
from sample_app.ecommerce.payment import process_payment

def test_cart_total():
    assert calculate_cart_total([(100, 2), (50, 1)]) == 250.0

def test_cart_rejects_negative_quantity():
    with pytest.raises(ValueError):
        calculate_cart_total([(100, -1)])

def test_payment_accepts_valid_amount():
    assert process_payment(250)["status"] == "approved"

def test_payment_rejects_zero_amount():
    assert process_payment(0)["status"] == "rejected"

def test_payment_rejects_negative_amount():
    # Intentionally fails until the payment validation bug is fixed.
    assert process_payment(-50)["status"] == "rejected"
