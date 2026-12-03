"""Integer parsing for REST query and path parameters.

An invalid value raises ValueError with the same message for query and path parameters.
Routes return that message as HTTP 400.
"""
from collections.abc import Mapping
from typing import Any

from starlette.requests import Request


def _parse_int(name: str, raw: Any) -> int:
    try:
        return int(raw)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid value for '{name}': must be an integer") from None


def parse_int_param(
    params: Mapping[str, Any], name: str, default: int | None = None,
) -> int | None:
    """Parse an optional integer query parameter; return default when it is absent.

    Raises:
        ValueError: If value is not a valid integer
    """
    raw = params.get(name)
    return default if raw is None else _parse_int(name, raw)


def parse_str_param(params: Mapping[str, Any], name: str) -> str | None:
    """Parse an optional string query parameter.

    Absent means "no filter" and returns None. A present-but-blank value raises
    ValueError, because silently dropping it would return an unfiltered page.
    The value is matched exactly as stored; nothing is stripped or normalised.

    Raises:
        ValueError: If the value is empty or whitespace only
    """
    if name not in params:
        return None
    raw = params.get(name)
    value = raw if isinstance(raw, str) else str(raw)
    if not value.strip():
        raise ValueError(f"Invalid value for '{name}': must be a non-empty string")
    return value


def parse_path_int(request: Request, name: str) -> int:
    """Parse a required integer path parameter.

    Raises:
        ValueError: If value is not a valid integer
    """
    return _parse_int(name, request.path_params[name])
