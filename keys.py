"""API key pool loading, primary/fallback ordering, manual pinning, and rotation management."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

logger = logging.getLogger("chatbot.keys")

DEFAULT_VERTEX_ENDPOINT_TEMPLATE = (
    "https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent"
)
DEFAULT_PROVIDER = "vertex"
_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


class KeyPoolError(RuntimeError):
    """Raised when no usable API keys can be loaded."""


@dataclass
class KeyEntry:
    api_key: str
    project_id: str
    source: str = ""
    disabled: bool = False
    endpoint_template: str = DEFAULT_VERTEX_ENDPOINT_TEMPLATE
    provider: str = DEFAULT_PROVIDER
    fallback: bool = False

    def __repr__(self) -> str:
        return (
            f"KeyEntry(project_id={self.project_id!r}, provider={self.provider!r}, "
            f"fallback={self.fallback}, source={self.source!r}, disabled={self.disabled})"
        )


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1].strip()
    return value


def parse_key_file(path: Path) -> KeyEntry | None:
    """Parse API_KEY=, PROJECT_ID=, and optional routing metadata from a single .txt file.

    Supported optional fields:
    - ENDPOINT_TEMPLATE=... (must contain '{model}' placeholder; defaults to Vertex Express)
    - PROVIDER=vertex|aistudio|... (defaults to 'vertex')
    - TIER=primary|fallback (or PRIORITY=primary|fallback or FALLBACK=1/true)

    Never logs the API key value.
    """
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning(
            "key_file_read_error file=%s err=%s", path.name, type(exc).__name__
        )
        return None

    api_key = ""
    project_id = ""
    endpoint_template = DEFAULT_VERTEX_ENDPOINT_TEMPLATE
    provider = DEFAULT_PROVIDER
    fallback = False

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        field, value = line.split("=", 1)
        field = field.strip()
        if field.startswith("export "):
            field = field[len("export ") :].strip()
        value = _strip_quotes(value.strip())

        if field == "API_KEY":
            api_key = value
        elif field == "PROJECT_ID":
            project_id = value
        elif field == "ENDPOINT_TEMPLATE" and value:
            if "{model}" not in value:
                logger.warning(
                    "key_file_invalid_endpoint file=%s reason=missing_model_placeholder",
                    path.name,
                )
            else:
                endpoint_template = value
        elif field == "PROVIDER" and value:
            provider = value.lower()
        elif field in ("TIER", "PRIORITY") and value:
            fallback = value.lower() == "fallback"
        elif field == "FALLBACK" and value:
            fallback = value.lower() in _TRUTHY_VALUES

    if not api_key:
        logger.warning("key_file_skipped file=%s reason=missing_api_key", path.name)
        return None

    if not project_id:
        project_id = path.stem
        logger.warning(
            "key_file_missing_project_id file=%s fallback_project_id=%s",
            path.name,
            project_id,
        )

    return KeyEntry(
        api_key=api_key,
        project_id=project_id,
        source=path.name,
        endpoint_template=endpoint_template,
        provider=provider,
        fallback=fallback,
    )


class KeyPool:
    """Manages primary and fallback API keys with round-robin, manual selection, and 401 invalidation."""

    def __init__(self, entries: Iterable[KeyEntry]) -> None:
        raw_entries = list(entries)
        if not raw_entries:
            raise KeyPoolError("Key 池不能为空")
        # Keep primary keys ordered ahead of fallback keys while preserving load order within each group.
        self._entries: list[KeyEntry] = [
            e for e in raw_entries if not e.fallback
        ] + [e for e in raw_entries if e.fallback]
        self._cursor: int = 0

    @classmethod
    def load_from_dir(cls, keys_dir: str | Path) -> "KeyPool":
        directory = Path(keys_dir)
        if not directory.exists() or not directory.is_dir():
            raise KeyPoolError(f"KEYS_DIR 不存在或不是目录: {directory}")

        entries: list[KeyEntry] = []
        for path in sorted(directory.glob("*.txt")):
            if not path.is_file():
                continue
            entry = parse_key_file(path)
            if entry is not None:
                entries.append(entry)

        if not entries:
            raise KeyPoolError(
                f"未从 KEYS_DIR ({directory}) 加载到任何可用 Key（需存在包含 API_KEY= 的 *.txt 文件）"
            )

        pool = cls(entries)
        logger.info(
            "key_pool_loaded count=%d primary=%d fallback=%d dir=%s",
            pool.total_count,
            len(pool.primary_entries),
            len(pool.fallback_entries),
            directory,
        )
        return pool

    @property
    def entries(self) -> tuple[KeyEntry, ...]:
        """Return all key entries (primary first, fallback after; never exposes secrets in repr)."""
        return tuple(self._entries)

    @property
    def primary_entries(self) -> tuple[KeyEntry, ...]:
        return tuple(e for e in self._entries if not e.fallback)

    @property
    def fallback_entries(self) -> tuple[KeyEntry, ...]:
        return tuple(e for e in self._entries if e.fallback)

    @property
    def total_count(self) -> int:
        return len(self._entries)

    @property
    def active_count(self) -> int:
        return sum(1 for entry in self._entries if not entry.disabled)

    @property
    def primary_active_count(self) -> int:
        return sum(1 for entry in self._entries if not entry.fallback and not entry.disabled)

    @property
    def fallback_active_count(self) -> int:
        return sum(1 for entry in self._entries if entry.fallback and not entry.disabled)

    @property
    def disabled_count(self) -> int:
        return sum(1 for entry in self._entries if entry.disabled)

    def get_by_project_id(self, project_id: str) -> KeyEntry | None:
        for entry in self._entries:
            if entry.project_id == project_id:
                return entry
        return None

    def next_candidates(
        self,
        *,
        selected_project_id: str | None = None,
        rotation_enabled: bool = True,
    ) -> list[KeyEntry]:
        """Return ordered candidate keys according to selection, tier, and rotation policy.

        Policies:
        - selected=None, rotation=True: round-robin across active primary keys (advancing cursor
          only within primary pool), then append active fallback keys strictly at the end.
        - selected=None, rotation=False: first active primary key (or first active fallback if no
          primary is active), with no cursor advance or failover.
        - selected=<pid>, rotation=False: selected key only (empty if missing/disabled).
        - selected=<pid>, rotation=True: selected key first (if active), then remaining active
          primary keys, then remaining active fallback keys.
        """
        if selected_project_id is not None:
            selected = self.get_by_project_id(selected_project_id)
            if not rotation_enabled:
                if selected is not None and not selected.disabled:
                    return [selected]
                return []

            candidates: list[KeyEntry] = []
            if selected is not None and not selected.disabled:
                candidates.append(selected)
            for entry in self._entries:
                if entry is selected or entry.disabled:
                    continue
                candidates.append(entry)
            return candidates

        if not rotation_enabled:
            for entry in self._entries:
                if not entry.disabled:
                    return [entry]
            return []

        primary = [e for e in self._entries if not e.fallback]
        fallback = [e for e in self._entries if e.fallback]

        if not primary:
            # Edge case: pool contains only fallback entries.
            total_fb = len(fallback)
            candidates = []
            first_idx: int | None = None
            for offset in range(total_fb):
                idx = (self._cursor + offset) % total_fb
                entry = fallback[idx]
                if not entry.disabled:
                    if first_idx is None:
                        first_idx = idx
                    candidates.append(entry)
            if first_idx is not None:
                self._cursor = (first_idx + 1) % total_fb
            return candidates

        total_primary = len(primary)
        candidates = []
        first_active_idx: int | None = None

        for offset in range(total_primary):
            idx = (self._cursor + offset) % total_primary
            entry = primary[idx]
            if not entry.disabled:
                if first_active_idx is None:
                    first_active_idx = idx
                candidates.append(entry)

        if first_active_idx is not None:
            self._cursor = (first_active_idx + 1) % total_primary

        for entry in fallback:
            if not entry.disabled:
                candidates.append(entry)

        return candidates

    def mark_invalid(self, entry: KeyEntry) -> None:
        """Disable a key after HTTP 401 credential failure so subsequent requests skip it.

        Note: HTTP 403 is handled as model-level unavailability in vertex.py and does not mark the key invalid.
        """
        if not entry.disabled:
            entry.disabled = True
            logger.error(
                "key_marked_invalid project_id=%s provider=%s fallback=%s active=%d total=%d",
                entry.project_id,
                entry.provider,
                entry.fallback,
                self.active_count,
                self.total_count,
            )

    def restore_all(self) -> int:
        """Re-enable all previously invalidated keys and return how many were restored."""
        restored = 0
        for entry in self._entries:
            if entry.disabled:
                entry.disabled = False
                restored += 1
        if restored:
            logger.info(
                "keys_restored count=%d active=%d total=%d",
                restored,
                self.active_count,
                self.total_count,
            )
        return restored
