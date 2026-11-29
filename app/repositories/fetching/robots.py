"""Minimal robots.txt parsing and matching.

``urllib.robotparser`` compares a crawler's user agent against a group name with a
substring test, so a group for ``Fetch`` also matches ``forgetful-source-fetcher``. That is
not what RFC 9309 describes, and it silently blocks pages a host allows. This module
selects the group whose name equals the crawler's product token exactly, falling back to
``*``, and resolves paths by longest match with ``Allow`` winning ties, which is the rule
the RFC states.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RobotsRules:
    """The rules that apply to one crawler token, in the order they were declared."""

    rules: tuple[tuple[bool, str], ...] = ()

    def allows(self, path: str) -> bool:
        """Whether ``path`` may be fetched. True when no rule matches."""
        if not path:
            path = "/"
        best: tuple[bool, int] | None = None
        for allow, pattern in self.rules:
            if not pattern:
                continue
            if not _pattern_matches(pattern, path):
                continue
            length = len(pattern)
            if best is None or length > best[1] or (length == best[1] and allow):
                best = (allow, length)
        return True if best is None else best[0]


def parse_robots(text: str, product_token: str) -> RobotsRules:
    """Parse robots.txt and return the rules for ``product_token``.

    Args:
        text: robots.txt body
        product_token: The crawler's product token, without a version suffix

    Returns:
        Rules from the most specific matching group, or from ``*``, or empty when the host
        declares neither. Empty rules allow every path.
    """
    groups: dict[str, list[tuple[bool, str]]] = {}
    agents: list[str] = []
    accepting_rules = False

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        key, separator, value = line.partition(":")
        if not separator:
            continue
        key = key.strip().lower()
        value = value.strip()

        if key == "user-agent":
            if accepting_rules:
                agents = []
                accepting_rules = False
            agents.append(value.lower())
            continue
        if key not in {"allow", "disallow"}:
            continue
        accepting_rules = True
        allow = key == "allow"
        for agent in agents or ["*"]:
            groups.setdefault(agent, []).append((allow, value))

    token = product_token.strip().lower()
    chosen = groups.get(token)
    if chosen is None:
        chosen = groups.get("*")
    if chosen is None:
        return RobotsRules()
    return RobotsRules(tuple(chosen))


def product_token(user_agent: str) -> str:
    """Return the product token of a user agent string, lowercased."""
    return user_agent.split("/", 1)[0].strip().lower()


_MATCH_CACHE: dict[str, re.Pattern[str]] = {}


def _pattern_matches(pattern: str, path: str) -> bool:
    """Match a robots path pattern, honouring ``*`` wildcards and a trailing ``$``."""
    literal = ""
    anchored = pattern.endswith("$")
    if anchored:
        pattern = pattern[:-1]
    parts = pattern.split("*")
    literal = ".*".join(re.escape(part) for part in parts)
    regex = f"^{literal}{'$' if anchored else ''}"
    compiled = _MATCH_CACHE.get(regex)
    if compiled is None:
        compiled = re.compile(regex)
        _MATCH_CACHE[regex] = compiled
    return compiled.match(path) is not None
