"""Canonical exact-token action-family taxonomy for benchmark gold actions.

The taxonomy intentionally classifies normalized action *tokens*, never
substrings.  In particular, ``PRESS_BACK`` is system navigation and cannot be
captured by the pointer token ``LONG_PRESS``.  When a gold action accepts
alternatives from more than one family, the fixed precedence below selects one
mutually exclusive family for the benchmark step.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final


ACTION_FAMILY_CONTRACT_VERSION: Final = "exact_token_action_family_v1"
ACTION_FAMILY_ORDER: Final = (
    "terminal",
    "text_entry",
    "viewport_navigation",
    "pointer",
    "system_navigation",
)
ACTION_FAMILY_PRIORITY: Final = {family: index for index, family in enumerate(ACTION_FAMILY_ORDER)}

EXACT_TOKEN_FAMILIES: Final = {
    "TASK_COMPLETE": "terminal",
    "TYPE": "text_entry",
    "SCROLL_DOWN": "viewport_navigation",
    "SCROLL_UP": "viewport_navigation",
    "CLICK": "pointer",
    "TAP": "pointer",
    "LONG_PRESS": "pointer",
    "HOME": "system_navigation",
    "PRESS_HOME": "system_navigation",
    "PRESS_BACK": "system_navigation",
    "PRESS_ENTER": "system_navigation",
}
PREFIX_TOKEN_FAMILIES: Final = {
    "SWIPE_": "viewport_navigation",
    "DRAG_": "viewport_navigation",
    "FLING_": "viewport_navigation",
}


class UnsupportedActionToken(ValueError):
    """Raised when a gold action token is outside the frozen accepted set."""


def normalize_action_token(token: object) -> str:
    """Return the exact normalized token or fail on an empty value."""

    normalized = str(token).strip().upper()
    if not normalized:
        raise UnsupportedActionToken("action token is empty")
    return normalized


def normalize_action_tokens(tokens: object) -> tuple[str, ...]:
    """Normalize a scalar or iterable action.type value deterministically."""

    if isinstance(tokens, str):
        values: Iterable[object] = (tokens,)
    elif isinstance(tokens, Iterable):
        values = tokens
    else:
        raise UnsupportedActionToken("action.type must be text or an iterable")
    normalized = tuple(sorted({normalize_action_token(token) for token in values}))
    if not normalized:
        raise UnsupportedActionToken("action.type has no accepted alternatives")
    return normalized


def action_family_for_token(token: object) -> str:
    """Map one normalized token with exact equality or a frozen prefix."""

    normalized = normalize_action_token(token)
    family = EXACT_TOKEN_FAMILIES.get(normalized)
    if family is not None:
        return family
    for prefix, prefix_family in PREFIX_TOKEN_FAMILIES.items():
        if normalized.startswith(prefix) and len(normalized) > len(prefix):
            return prefix_family
    raise UnsupportedActionToken(f"unsupported exact action token: {normalized}")


def action_family(tokens: object) -> str:
    """Assign one family using terminal > text > viewport > pointer > system."""

    families = {action_family_for_token(token) for token in normalize_action_tokens(tokens)}
    return min(families, key=ACTION_FAMILY_PRIORITY.__getitem__)


def action_tokens_from_step(step: object) -> tuple[str, ...]:
    """Extract normalized alternatives from a gold step or action object."""

    if not isinstance(step, dict):
        raise UnsupportedActionToken("gold step must be an object")
    action = step.get("action", step)
    if not isinstance(action, dict):
        raise UnsupportedActionToken("gold action must be an object")
    return normalize_action_tokens(action.get("type"))


def action_family_from_step(step: object) -> str:
    """Assign the canonical family to a gold step or action object."""

    return action_family(action_tokens_from_step(step))


def accepted_token_inventory() -> dict[str, object]:
    """Return the frozen accepted-token contract for machine-readable audits."""

    return {
        "contract_version": ACTION_FAMILY_CONTRACT_VERSION,
        "precedence": list(ACTION_FAMILY_ORDER),
        "exact_tokens": dict(sorted(EXACT_TOKEN_FAMILIES.items())),
        "prefix_tokens": dict(sorted(PREFIX_TOKEN_FAMILIES.items())),
    }
