"""robots.txt rules with wildcard support.

Kapruka's robots.txt uses `*` and `$` in paths (e.g. `Disallow: /*?*subcat=`), which the
stdlib `urllib.robotparser` does not understand. Matching follows RFC 9309: the most specific
(longest) matching rule wins, and `Allow` wins a tie.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit


@dataclass(frozen=True)
class _Rule:
    allow: bool
    path: str
    pattern: re.Pattern[str]


def _compile(path: str) -> re.Pattern[str]:
    anchored = path.endswith("$")
    body = path[:-1] if anchored else path
    regex = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile(regex + ("$" if anchored else ""))


@dataclass
class RobotsRules:
    rules: list[_Rule] = field(default_factory=list)
    sitemaps: list[str] = field(default_factory=list)
    content_signal: dict[str, str] = field(default_factory=dict)

    @classmethod
    def parse(cls, text: str, user_agent: str) -> "RobotsRules":
        groups: list[tuple[list[str], list[_Rule], dict[str, str]]] = []
        sitemaps: list[str] = []
        agents: list[str] = []
        rules: list[_Rule] = []
        signal: dict[str, str] = {}
        in_rules = False  # a user-agent line after rules starts a new group

        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, value = (s.strip() for s in line.split(":", 1))
            key = key.lower()
            if key == "sitemap":
                sitemaps.append(value)
            elif key == "user-agent":
                if in_rules:
                    groups.append((agents, rules, signal))
                    agents, rules, signal, in_rules = [], [], {}, False
                agents.append(value.lower())
            elif key in ("allow", "disallow"):
                in_rules = True
                if value:  # an empty Disallow means "allow all"
                    rules.append(_Rule(key == "allow", value, _compile(value)))
            elif key == "content-signal":
                in_rules = True
                for part in value.split(","):
                    if "=" in part:
                        k, v = (s.strip() for s in part.split("=", 1))
                        signal[k.lower()] = v.lower()
        if agents:
            groups.append((agents, rules, signal))

        ua = user_agent.lower()
        chosen = None
        best = -1
        for g_agents, g_rules, g_signal in groups:
            for a in g_agents:
                if a != "*" and a in ua and len(a) > best:
                    chosen, best = (g_rules, g_signal), len(a)
        if chosen is None:
            chosen = next(((r, s) for a, r, s in groups if "*" in a), ([], {}))
        return cls(rules=list(chosen[0]), sitemaps=sitemaps, content_signal=dict(chosen[1]))

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        best: _Rule | None = None
        for rule in self.rules:
            if rule.pattern.match(target):
                if (
                    best is None
                    or len(rule.path) > len(best.path)
                    or (len(rule.path) == len(best.path) and rule.allow)
                ):
                    best = rule
        return True if best is None else best.allow
