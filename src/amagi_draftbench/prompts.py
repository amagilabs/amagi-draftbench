"""Prompt sets.

`default` is upstream draftbench's set: code, JSON and a list, all predictable enough for a draft model to guess.
`edit` asks the model to hand back text it was given with a small change. Output that copies the prompt is where
n-gram / prompt-lookup drafting (no draft model at all) earns its keep, so it gets its own set.
"""
from __future__ import annotations

# Unscored warm-up request. Kept unrelated to the scored prompts so it cannot seed an n-gram table with their text.
WARMUP = "Reply with one word: ready."

DEFAULT = {
    "code": (
        "Write a Python class for a binary search tree with insert, delete, search, and in-order traversal "
        "methods. Include docstrings and type hints."
    ),
    "json": (
        "Generate a JSON array of 10 fictional users. Each user should have: id, firstName, lastName, email, age, "
        "address (with street, city, zipCode), and a list of 3 hobbies."
    ),
    "list": (
        "List the 20 largest countries by area. For each, provide: name, capital, population, and area in square "
        "kilometers. Format as a numbered list."
    ),
}

_EDIT_CODE = '''def summarize(orders):
    totals = {}
    counts = {}
    for o in orders:
        c = o["customer"]
        totals[c] = totals.get(c, 0) + o["amount"]
        counts[c] = counts.get(c, 0) + 1
    out = []
    for c in totals:
        avg = totals[c] / counts[c]
        out.append({"customer": c, "total": totals[c], "orders": counts[c], "average": avg})
    out.sort(key=lambda r: r["total"], reverse=True)
    return out


def top_customers(orders, n=5):
    rows = summarize(orders)
    return [r["customer"] for r in rows[:n]]


def late_orders(orders, today):
    late = []
    for o in orders:
        if o["due"] < today and not o["paid"]:
            late.append(o)
    late.sort(key=lambda o: o["due"])
    return late
'''

_EDIT_TEXT = (
    "Our office moves to the new building on Monday. Please pack your desk on Friday afternon and label every box "
    "with your name and floor number. The movers will take boxes, monitors and chairs, but not plants, personal "
    "electronics or anything in the kitchen. IT will disconect all computers on Friday at 4 pm and set them up "
    "again by Monday at 9 am. If your computer is not working on Monday, open a ticket instead of moving cables "
    "yourself. Parking at the new building is on levels 2 and 3; level 1 is for visitors. Your current badge will "
    "work at the new front door from Monday morning. The kitchen on the fourth floor will open on Wednesday, so "
    "plan to bring lunch or use the cafe across the street on Monday and Tuesday. Thank you for your patience "
    "during the move, and please send any questions to the office manager before Thursday."
)

EDIT = {
    "edit_code": (
        "Add type hints and a one-line docstring to every function in this Python module. Do not change any "
        "logic. Return the complete module in one code block.\n\n```python\n" + _EDIT_CODE + "```"
    ),
    "edit_text": (
        "Fix the spelling mistakes in this memo and return the full corrected memo, unchanged otherwise:\n\n"
        + _EDIT_TEXT
    ),
}

SETS = {"default": DEFAULT, "edit": EDIT, "all": {**DEFAULT, **EDIT}}


def get(name: str) -> dict:
    """Return {prompt_id: text} for a named set; raises ValueError for an unknown name."""
    if name not in SETS:
        raise ValueError(f"unknown prompt set {name!r}; choose from {', '.join(SETS)}")
    return dict(SETS[name])


def custom(texts: list) -> dict:
    return {f"custom{i + 1}": t for i, t in enumerate(texts)}
