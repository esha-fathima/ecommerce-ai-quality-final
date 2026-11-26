def process_payment(amount, method="card"):
    # Intentionally contains a bug for the demonstration:
    # negative amounts are not rejected.
    if amount == 0:
        return {"status": "rejected", "reason": "amount must be positive"}
    if method not in {"card", "upi"}:
        return {"status": "rejected", "reason": "unsupported payment method"}
    return {"status": "approved", "amount": amount, "method": method}
