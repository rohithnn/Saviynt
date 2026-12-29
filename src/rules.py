"""SoD rule loader and strict validator for rules.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import yaml

from src.schema import VALID_RISK_LEVELS

RISK_ORDER: Dict[str, int] = {
    "critical": 0,
    "high": 1,
    "medium": 2,
    "low": 3,
}


@dataclass(frozen=True)
class SoDRule:
    """Validated Separation-of-Duties rule."""

    id: str
    name: str
    entitlements: Tuple[str, ...]
    risk: str
    description: str
    is_three_way: bool
    is_cross_app: bool = False
    mask: int = 0


def load_rules(
    rules_path: Path,
    known_entitlements: Optional[Iterable[str]] = None,
    entitlement_to_app: Optional[Dict[str, str]] = None,
) -> List[SoDRule]:
    """Load and validate rules.yaml. Raises ValueError on any schema violation."""
    if not rules_path.exists():
        raise FileNotFoundError(f"Rules file not found: {rules_path}")

    with open(rules_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict) or "rules" not in raw or not isinstance(raw["rules"], list):
        raise ValueError("rules.yaml must contain a top-level 'rules' list")

    known_set: Optional[Set[str]] = set(known_entitlements) if known_entitlements is not None else None
    seen_ids: Set[str] = set()
    rules: List[SoDRule] = []

    required_fields = {"id", "name", "entitlements", "risk", "description"}

    for idx, entry in enumerate(raw["rules"]):
        if not isinstance(entry, dict):
            raise ValueError(f"Rule at index {idx} must be a mapping")
        missing = required_fields - set(entry.keys())
        if missing:
            raise ValueError(f"Rule at index {idx} missing required fields: {sorted(missing)}")

        rid = str(entry["id"]).strip()
        if not rid:
            raise ValueError(f"Rule at index {idx} has empty id")
        if rid in seen_ids:
            raise ValueError(f"Duplicate rule id: {rid}")
        seen_ids.add(rid)

        name = str(entry["name"]).strip()
        desc = str(entry["description"]).strip()
        if not name or not desc:
            raise ValueError(f"Rule '{rid}' must have non-empty name and description")

        risk = str(entry["risk"]).strip().lower()
        if risk not in VALID_RISK_LEVELS:
            raise ValueError(f"Rule '{rid}' has invalid risk '{risk}' (expected one of {sorted(VALID_RISK_LEVELS)})")

        ents = entry["entitlements"]
        if not isinstance(ents, list) or len(ents) not in (2, 3):
            raise ValueError(f"Rule '{rid}' must specify 2 or 3 entitlements")

        ent_tuple = tuple(str(e).strip() for e in ents)
        if any(not e for e in ent_tuple):
            raise ValueError(f"Rule '{rid}' contains an empty entitlement id")
        if len(set(ent_tuple)) != len(ent_tuple):
            raise ValueError(f"Rule '{rid}' contains duplicate entitlements: {ent_tuple}")

        if known_set is not None:
            unknown = [e for e in ent_tuple if e not in known_set]
            if unknown:
                raise ValueError(f"Rule '{rid}' references unknown entitlements: {unknown}")

        is_cross = False
        if entitlement_to_app is not None:
            apps = {entitlement_to_app.get(e, "") for e in ent_tuple}
            is_cross = len(apps) > 1

        rules.append(
            SoDRule(
                id=rid,
                name=name,
                entitlements=ent_tuple,
                risk=risk,
                description=desc,
                is_three_way=(len(ent_tuple) == 3),
                is_cross_app=is_cross,
            )
        )

    if not rules:
        raise ValueError("rules.yaml must define at least one rule")

    return rules
