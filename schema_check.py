"""Part A, Task 4: validate subscriber records against a fixed schema.

The validator only reports problems. It never normalises, so 'One-Year' is a violation.
"""
MISSING = {"", "NA", "null", "None"}

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def is_missing(value):
    """True for None, an empty string or one of the placeholders NA, null, None."""
    return value is None or str(value).strip() in MISSING


def safe_int(value):
    """Return int(value), or None when it cannot be converted."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value):
    """Return float(value), or None when it cannot be converted."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


CONVERTERS = {"str": str, "int": safe_int, "float": safe_float}


def validate_record(record, schema):
    """Return the list of (field, rule) pairs that the record breaks; empty when it is valid."""
    problems = []
    for field, rules in schema.items():
        raw = record.get(field)
        if is_missing(raw):
            if rules.get("required"):
                problems.append((field, "required"))
            continue
        value = CONVERTERS[rules["type"]](raw)
        if value is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and value < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and value > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems
