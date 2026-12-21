"""Deterministic retail support tool suite."""

from app.tools.eligibility import check_return_eligibility
from app.tools.models import ToolResult, WhatIfOverrides
from app.tools.orders import lookup_orders
from app.tools.refund import calculate_refund
from app.tools.returns import raise_return_request
from app.tools.warranty import check_warranty

__all__ = [
    "ToolResult",
    "WhatIfOverrides",
    "lookup_orders",
    "check_return_eligibility",
    "calculate_refund",
    "check_warranty",
    "raise_return_request",
]
