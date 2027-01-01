"""In-memory conversation context store, cooldown tracker, and runtime routing state."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

logger = logging.getLogger("chatbot.state")

PROVIDER_MODEL_ALIASES: dict[str, str] = {
    "pg": "aistudio",
}


def normalize_provider_models(
    provider_models: Mapping[str, Sequence[str]] | None,
) -> dict[str, tuple[str, ...]]:
    """Normalize a provider -> ordered model list mapping."""
    normalized: dict[str, tuple[str, ...]] = {}
    if not provider_models:
        return normalized
    for raw_provider, raw_models in provider_models.items():
        key = str(raw_provider).strip().lower()
        if not key:
            continue
        deduped: list[str] = []
        seen: set[str] = set()
        for m in raw_models:
            cleaned = str(m).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)
        if deduped:
            normalized[key] = tuple(deduped)
    return normalized


def select_models_for_provider(
    active_models: tuple[str, ...],
    provider: str,
    provider_models: Mapping[str, tuple[str, ...]],
) -> tuple[str, ...]:
    """Return ordered models for a provider while honoring single-model pinning."""
    if len(active_models) == 1:
        return active_models
    key = (provider or "").strip().lower()
    if key in provider_models and provider_models[key]:
        return provider_models[key]
    alias = PROVIDER_MODEL_ALIASES.get(key)
    if alias and alias in provider_models and provider_models[alias]:
        return provider_models[alias]
    return active_models


class ContextStore:
    """Stores recent alternating user/model rounds per scope.

    - Guild shared context uses scope ``(-guild_id, 0)`` so all channels and
      members in the same server share one continuous conversation timeline.
    - DM context uses ``(channel_id, user_id)`` so private conversations stay
      strictly isolated per user.

    Supports optional SQLite persistence so conversation history survives
    key switches, model switches, and service restarts.
    """

    @staticmethod
    def guild_scope(guild_id: int) -> tuple[int, int]:
        """Return the collision-free (channel_id, user_id) key for guild-shared context."""
        gid = abs(int(guild_id))
        if gid <= 0:
            raise ValueError("guild_id 必须为正整数")
        return (-gid, 0)

    def __init__(
        self,
        max_rounds: int = 10,
        *,
        db_path: str | Path | None = None,
    ) -> None:
        if max_rounds < 0:
            raise ValueError("max_rounds 不能为负数")
        self.max_rounds = max_rounds
        self._store: dict[tuple[int, int], list[dict[str, Any]]] = {}
        self._db_path: Path | None = Path(db_path) if db_path is not None else None
        self._conn: sqlite3.Connection | None = None
        if self._db_path is not None:
            self._init_db()
            self._load_all()

    def _init_db(self) -> None:
        assert self._db_path is not None
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self._db_path.parent, 0o700)
            except OSError:
                pass
            conn = sqlite3.connect(str(self._db_path))
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contexts (
                    channel_id INTEGER NOT NULL,
                    user_id INTEGER NOT NULL,
                    history_json TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (channel_id, user_id)
                )
                """
            )
            conn.commit()
            try:
                os.chmod(self._db_path, 0o600)
            except OSError:
                pass
            self._conn = conn
        except (OSError, sqlite3.Error) as exc:
            logger.warning("context_db_init_failed err=%s", type(exc).__name__)
            self._conn = None

    def _load_all(self) -> None:
        if self._conn is None or self.max_rounds <= 0:
            return
        max_entries = self.max_rounds * 2
        loaded = 0
        try:
            rows = self._conn.execute(
                "SELECT channel_id, user_id, history_json FROM contexts"
            ).fetchall()
        except sqlite3.Error as exc:
            logger.warning("context_db_load_failed err=%s", type(exc).__name__)
            return

        for channel_id, user_id, raw_json in rows:
            try:
                parsed = json.loads(raw_json)
            except ValueError:
                continue
            if not isinstance(parsed, list):
                continue
            cleaned: list[dict[str, Any]] = []
            for turn in parsed:
                if not isinstance(turn, dict):
                    continue
                role = turn.get("role")
                parts = turn.get("parts")
                if role in ("user", "model") and isinstance(parts, list):
                    valid_parts = [dict(p) for p in parts if isinstance(p, dict)]
                    if valid_parts:
                        cleaned.append({"role": role, "parts": valid_parts})
            if len(cleaned) > max_entries:
                cleaned = cleaned[-max_entries:]
            if cleaned:
                self._store[(int(channel_id), int(user_id))] = cleaned
                loaded += 1

        if loaded:
            logger.info("context_db_loaded sessions=%d", loaded)

    def _persist_session(self, channel_id: int, user_id: int, history: list[dict[str, Any]]) -> None:
        if self._conn is None:
            return
        try:
            serialized = json.dumps(history, ensure_ascii=False)
            self._conn.execute(
                """
                INSERT INTO contexts (channel_id, user_id, history_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(channel_id, user_id) DO UPDATE SET
                    history_json = excluded.history_json,
                    updated_at = excluded.updated_at
                """,
                (channel_id, user_id, serialized, time.time()),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            logger.warning("context_db_write_failed err=%s", type(exc).__name__)

    def _delete_session(self, channel_id: int, user_id: int) -> None:
        if self._conn is None:
            return
        try:
            self._conn.execute(
                "DELETE FROM contexts WHERE channel_id = ? AND user_id = ?",
                (channel_id, user_id),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            logger.warning("context_db_delete_failed err=%s", type(exc).__name__)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None

    def get_history(self, channel_id: int, user_id: int) -> list[dict[str, Any]]:
        """Return a safe copy of the stored conversation history."""
        items = self._store.get((channel_id, user_id))
        if not items:
            return []
        return [
            {
                "role": turn["role"],
                "parts": [dict(part) for part in turn["parts"]],
            }
            for turn in items
        ]

    def append_round(
        self,
        channel_id: int,
        user_id: int,
        user_text: str,
        model_text: str,
    ) -> None:
        """Append one user/model round and truncate oldest rounds beyond max_rounds."""
        if self.max_rounds <= 0:
            return

        key = (channel_id, user_id)
        history = self._store.setdefault(key, [])
        history.append({"role": "user", "parts": [{"text": user_text}]})
        history.append({"role": "model", "parts": [{"text": model_text}]})

        max_entries = self.max_rounds * 2
        if len(history) > max_entries:
            del history[:-max_entries]

        self._persist_session(channel_id, user_id, history)

    def clear(self, channel_id: int, user_id: int) -> bool:
        """Clear context for (channel_id, user_id); return True if history existed."""
        existed = self._store.pop((channel_id, user_id), None) is not None
        self._delete_session(channel_id, user_id)
        return existed

    def round_count(self, channel_id: int, user_id: int) -> int:
        return len(self._store.get((channel_id, user_id), ())) // 2

    def get_guild_history(self, guild_id: int) -> list[dict[str, Any]]:
        """Return a safe copy of the guild-wide shared conversation history."""
        cid, uid = self.guild_scope(guild_id)
        return self.get_history(cid, uid)

    def append_guild_round(
        self,
        guild_id: int,
        user_text: str,
        model_text: str,
    ) -> None:
        """Append one user/model round to the guild-wide shared context."""
        cid, uid = self.guild_scope(guild_id)
        self.append_round(cid, uid, user_text, model_text)

    def clear_guild(self, guild_id: int) -> bool:
        """Clear guild-wide shared context; return True if history existed."""
        cid, uid = self.guild_scope(guild_id)
        return self.clear(cid, uid)

    def guild_round_count(self, guild_id: int) -> int:
        cid, uid = self.guild_scope(guild_id)
        return self.round_count(cid, uid)


class CooldownTracker:
    """Per-user rate limit tracker using a monotonic clock."""

    def __init__(
        self,
        cooldown_seconds: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds 不能为负数")
        self.cooldown_seconds = float(cooldown_seconds)
        self._clock = clock
        self._last_used: dict[int, float] = {}

    def remaining(self, user_id: int) -> float:
        """Return remaining cooldown seconds without consuming."""
        if self.cooldown_seconds <= 0:
            return 0.0
        last = self._last_used.get(user_id)
        if last is None:
            return 0.0
        elapsed = self._clock() - last
        if elapsed >= self.cooldown_seconds:
            return 0.0
        return self.cooldown_seconds - elapsed

    def check_and_consume(self, user_id: int) -> float:
        """Check cooldown; if allowed, record timestamp and return 0.0, else return remaining seconds."""
        if self.cooldown_seconds <= 0:
            return 0.0

        now = self._clock()
        last = self._last_used.get(user_id)
        if last is not None:
            elapsed = now - last
            if elapsed < self.cooldown_seconds:
                return self.cooldown_seconds - elapsed

        if len(self._last_used) > 10_000:
            cutoff = now - self.cooldown_seconds
            self._last_used = {
                uid: ts for uid, ts in self._last_used.items() if ts > cutoff
            }

        self._last_used[user_id] = now
        return 0.0


class RuntimeRoutingStore:
    """Mutable runtime routing configuration (models, pinned key, key rotation).

    Optionally persists non-secret routing overrides to a local JSON file.
    Never stores API keys or tokens.
    """

    def __init__(
        self,
        *,
        default_models: Sequence[str],
        provider_models: Mapping[str, Sequence[str]] | None = None,
        settings_path: str | Path | None = None,
        valid_project_ids: Sequence[str] | None = None,
    ) -> None:
        if not default_models:
            raise ValueError("default_models 不能为空")
        self.default_models: tuple[str, ...] = tuple(default_models)
        self._models: tuple[str, ...] = self.default_models
        self._provider_models: dict[str, tuple[str, ...]] = normalize_provider_models(
            provider_models
        )
        self._selected_project_id: str | None = None
        self._rotation_enabled: bool = True
        self._channel_context_enabled: bool = True
        self._settings_path: Path | None = (
            Path(settings_path) if settings_path is not None else None
        )
        if self._settings_path is not None:
            self._load(valid_project_ids=valid_project_ids)

    @property
    def models(self) -> tuple[str, ...]:
        return self._models

    @property
    def provider_models(self) -> dict[str, tuple[str, ...]]:
        return dict(self._provider_models)

    def models_for_provider(self, provider: str) -> tuple[str, ...]:
        """Return the active model order for the given provider."""
        return select_models_for_provider(self._models, provider, self._provider_models)

    @property
    def selected_project_id(self) -> str | None:
        return self._selected_project_id

    @property
    def rotation_enabled(self) -> bool:
        return self._rotation_enabled

    @property
    def channel_context_enabled(self) -> bool:
        return self._channel_context_enabled

    def set_selected_key(self, project_id: str | None) -> None:
        cleaned = project_id.strip() if isinstance(project_id, str) else None
        self._selected_project_id = cleaned or None
        self._save()

    def set_rotation(self, enabled: bool) -> None:
        self._rotation_enabled = bool(enabled)
        self._save()

    def toggle_rotation(self) -> bool:
        self._rotation_enabled = not self._rotation_enabled
        self._save()
        return self._rotation_enabled

    def set_channel_context_enabled(self, enabled: bool) -> None:
        self._channel_context_enabled = bool(enabled)
        self._save()

    def toggle_channel_context(self) -> bool:
        self._channel_context_enabled = not self._channel_context_enabled
        self._save()
        return self._channel_context_enabled

    def set_models(self, models: Sequence[str]) -> None:
        deduped: list[str] = []
        seen: set[str] = set()
        for m in models:
            cleaned = str(m).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                deduped.append(cleaned)
        if not deduped:
            raise ValueError("模型列表至少需要保留 1 个模型")
        self._models = tuple(deduped)
        self._save()

    def set_priority_model(self, model: str) -> None:
        cleaned = model.strip()
        if not cleaned:
            raise ValueError("模型名称不能为空")
        rest = [m for m in self._models if m != cleaned]
        self._models = (cleaned, *rest)
        self._save()

    def apply_multiselect_models(
        self,
        selected: Sequence[str],
        catalog_order: Sequence[str],
    ) -> None:
        """Update active model list from multi-select while keeping prior priority order."""
        selected_set = {m.strip() for m in selected if m.strip()}
        if not selected_set:
            raise ValueError("至少需要选择 1 个模型")

        ordered: list[str] = []
        seen: set[str] = set()
        # 1. Preserve current relative priority of previously active models.
        for m in self._models:
            if m in selected_set and m not in seen:
                seen.add(m)
                ordered.append(m)
        # 2. Append newly checked models in catalog order.
        for m in catalog_order:
            if m in selected_set and m not in seen:
                seen.add(m)
                ordered.append(m)
        # 3. Append any remaining custom selections.
        for m in selected:
            cleaned = m.strip()
            if cleaned in selected_set and cleaned not in seen:
                seen.add(cleaned)
                ordered.append(cleaned)

        self._models = tuple(ordered)
        self._save()

    def reset_defaults(self) -> None:
        self._models = self.default_models
        self._selected_project_id = None
        self._rotation_enabled = True
        self._channel_context_enabled = True
        self._clear_file()

    def strategy_summary(self, *, include_project_id: bool = True) -> str:
        if self._selected_project_id is None:
            if self._rotation_enabled:
                return "自动轮询全部可用 Key"
            return "固定调用首个可用 Key（关闭轮询）"

        target = f"`{self._selected_project_id}`" if include_project_id else "指定单 Key"
        if self._rotation_enabled:
            return f"优先调用 {target}，失败时轮换其他 Key"
        return f"固定调用 {target}（关闭轮询）"

    def _load(self, *, valid_project_ids: Sequence[str] | None = None) -> None:
        assert self._settings_path is not None
        if not self._settings_path.exists():
            return
        try:
            raw = json.loads(self._settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(
                "runtime_settings_load_failed err=%s", type(exc).__name__
            )
            return
        if not isinstance(raw, dict):
            return

        raw_models = raw.get("models")
        if isinstance(raw_models, list):
            cleaned = [
                str(m).strip()
                for m in raw_models
                if isinstance(m, str) and m.strip()
            ]
            if cleaned:
                self._models = tuple(dict.fromkeys(cleaned))

        raw_rot = raw.get("rotation_enabled")
        if isinstance(raw_rot, bool):
            self._rotation_enabled = raw_rot

        raw_ch_ctx = raw.get("channel_context_enabled")
        if isinstance(raw_ch_ctx, bool):
            self._channel_context_enabled = raw_ch_ctx

        raw_pid = raw.get("selected_project_id")
        if isinstance(raw_pid, str) and raw_pid.strip():
            pid = raw_pid.strip()
            if valid_project_ids is None or pid in set(valid_project_ids):
                self._selected_project_id = pid
            else:
                logger.warning(
                    "runtime_settings_missing_key project_id=%s fallback=auto",
                    pid,
                )
                self._selected_project_id = None

    def _save(self) -> None:
        if self._settings_path is None:
            return
        payload = {
            "models": list(self._models),
            "selected_project_id": self._selected_project_id,
            "rotation_enabled": self._rotation_enabled,
            "channel_context_enabled": self._channel_context_enabled,
        }
        try:
            self._settings_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._settings_path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp_path.replace(self._settings_path)
        except OSError as exc:
            logger.warning(
                "runtime_settings_save_failed err=%s", type(exc).__name__
            )

    def _clear_file(self) -> None:
        if self._settings_path is None:
            return
        try:
            if self._settings_path.exists():
                self._settings_path.unlink()
        except OSError as exc:
            logger.warning(
                "runtime_settings_clear_failed err=%s", type(exc).__name__
            )
