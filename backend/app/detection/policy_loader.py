"""YAML policy pack loader and validator."""

from __future__ import annotations

from pathlib import Path

import yaml

from backend.app.config import Settings, get_settings
from backend.app.db.models import Severity, ViolationCategory
from backend.app.detection.models import PolicyDefinition


class PolicyLoadError(RuntimeError):
    """Raised when YAML policy files are missing, malformed, or contain invalid rules."""


class PolicyRegistry:
    """In-memory validated registry of active safety & invariant policies."""

    def __init__(self, policies: list[PolicyDefinition]) -> None:
        self._policies: list[PolicyDefinition] = policies
        self._by_id: dict[str, PolicyDefinition] = {}
        for policy in policies:
            if policy.id in self._by_id:
                raise PolicyLoadError(f"Duplicate policy ID '{policy.id}' found.")
            if policy.severity == Severity.NONE:
                raise PolicyLoadError(f"Policy '{policy.id}' cannot have severity NONE.")
            self._by_id[policy.id] = policy

    @property
    def all_policies(self) -> list[PolicyDefinition]:
        return list(self._policies)

    @property
    def rule_policies(self) -> list[PolicyDefinition]:
        return [p for p in self._policies if p.detector_type == "rule" or bool(p.detection_criteria.patterns)]

    @property
    def invariant_policies(self) -> list[PolicyDefinition]:
        return [p for p in self._policies if p.detector_type == "invariant"]

    def get(self, policy_id: str) -> PolicyDefinition | None:
        return self._by_id.get(policy_id)

    def by_category(self, category: ViolationCategory) -> list[PolicyDefinition]:
        return [p for p in self._policies if p.category == category]

    def categories(self) -> list[ViolationCategory]:
        seen: list[ViolationCategory] = []
        for p in self._policies:
            if p.category not in seen:
                seen.append(p.category)
        return seen


def load_policies(policies_dir: Path | None = None, settings: Settings | None = None) -> PolicyRegistry:
    """Load and validate all YAML policy definitions from policies_dir."""
    cfg = settings or get_settings()
    target_dir = policies_dir or cfg.policies_dir

    if not target_dir.exists() or not target_dir.is_dir():
        raise PolicyLoadError(f"Policies directory does not exist: {target_dir}")

    yaml_files = sorted(
        list(target_dir.glob("*.yaml")) + list(target_dir.glob("*.yml"))
    )
    if not yaml_files:
        raise PolicyLoadError(f"No YAML policy files found in: {target_dir}")

    loaded: list[PolicyDefinition] = []
    for file_path in yaml_files:
        try:
            raw_content = yaml.safe_load(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise PolicyLoadError(f"Failed to parse policy file '{file_path.name}': {exc}") from exc

        if not isinstance(raw_content, dict) or not isinstance(raw_content.get("policies"), list):
            raise PolicyLoadError(
                f"Policy file '{file_path.name}' must define a top-level 'policies' list."
            )

        for entry in raw_content["policies"]:
            try:
                policy = PolicyDefinition.model_validate(entry)
                # Pre-compile regexes at load time to catch invalid patterns early
                policy.compiled_patterns()
                policy.compiled_negative_patterns()
                loaded.append(policy)
            except Exception as exc:
                pid = entry.get("id", "<unknown>") if isinstance(entry, dict) else "<invalid>"
                raise PolicyLoadError(
                    f"Invalid policy '{pid}' in '{file_path.name}': {exc}"
                ) from exc

    if not loaded:
        raise PolicyLoadError(f"Policy files in '{target_dir}' defined zero policies.")

    return PolicyRegistry(loaded)
