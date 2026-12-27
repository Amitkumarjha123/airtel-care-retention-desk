"""Part E1: the one contract for ticket extraction. It writes the prompt and it checks the reply."""
import json

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False, "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}

TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    # In Python True is also an int, so booleans must be ruled out explicitly.
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}


def clean_for_prompt(text):
    """Remove exclamation marks and repeated spaces; shorter prompts cost less."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build the prompt. MESSAGE: must stay last, because the model reads what follows it as customer text."""
    lines = ["Write only valid JSON following this contract", json.dumps(CONTRACT, indent=1)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Parse the reply strictly. Anything that is not a JSON object raises ValueError; nothing is repaired."""
    result = json.loads(raw)  # json.JSONDecodeError is a ValueError
    if not isinstance(result, dict):
        raise ValueError("the reply is not a JSON object")
    return result


def check(result):
    """Return the list of contract problems in a parsed reply; empty when the reply is valid."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None and rule["nullable"]:
            continue
        if not TYPE_CHECKS[rule["type"]](value):
            problems.append("%s must be a %s" % (key, rule["type"]))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(rule["allowed"])))
    return problems
