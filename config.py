"""Configuration loading from environment variables and model catalog helpers."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DEFAULT_KEYS_DIR = "/opt/chatbot/keys"
DEFAULT_RUNTIME_SETTINGS_PATH = "/opt/chatbot/runtime_settings.json"
DEFAULT_CONTEXTS_DB_PATH = "/opt/chatbot/data/contexts.db"
DEFAULT_LIVELINESS_DB_PATH = "/opt/chatbot/data/liveliness.db"
DEFAULT_GROUP_PROFILE_PATH = "/opt/chatbot/data/group_profile.json"
DEFAULT_PERSONA_PATH = "/opt/chatbot/persona.json"
DEFAULT_ADMIN_ROLE_NAME = "管理员"
DEFAULT_CHANNEL_CONTEXT_LIMIT = 10
DEFAULT_CHANNEL_CONTEXT_MAX_CHARS = 1200
DEFAULT_AFFECTION_GAIN_PER_CHAT = 2
DEFAULT_AFFECTION_DAILY_CAP = 10
DEFAULT_REACTION_PROBABILITY = 0.15
DEFAULT_REPLY_SPLIT_THRESHOLD = 120
DEFAULT_REPLY_MAX_BUBBLES = 4
DEFAULT_REPLY_DELAY_MAX_SECONDS = 2.0
DEFAULT_REPLY_TOTAL_DELAY_MAX_SECONDS = 4.0
DEFAULT_MEMORY_SUMMARY_INTERVAL_ROUNDS = 20
DEFAULT_MEMORY_SUMMARY_BUFFER_ROUNDS = 30
DEFAULT_MEMORY_SUMMARY_TTL_DAYS = 30
DEFAULT_SUMMARY_MIN_INTERVAL_SECONDS = 60.0
DEFAULT_GROUP_PROFILE_INTERVAL_HOURS = 6.0
DEFAULT_GROUP_PROFILE_MESSAGE_THRESHOLD = 200
DEFAULT_GROUP_PROFILE_MIN_MESSAGES = 20
DEFAULT_GROUP_PROFILE_MAX_CHARS = 600
DEFAULT_GROUP_PROFILE_TTL_HOURS = 24.0

# (model_id, display_label, short_alias)
MODEL_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("gemini-4-hydrogen", "4h · Gemini 4 Hydrogen", "4h"),
    ("gemini-4-neon", "4n · Gemini 4 Neon", "4n"),
    ("gemini-4-carbon", "4c · Gemini 4 Carbon", "4c"),
    ("gemini-4-argon", "4a · Gemini 4 Argon", "4a"),
    ("gemini-3.1-pro-preview", "3.1 Pro · Gemini 3.1 Pro", "3.1pro"),
    ("gemini-3-flash-preview", "3 Flash · Gemini 3 Flash", "3flash"),
)

DEFAULT_MODELS: tuple[str, ...] = tuple(item[0] for item in MODEL_CATALOG)

DEFAULT_AISTUDIO_MODELS: tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-hydrogen",
)

MODEL_ALIASES: dict[str, str] = {
    "4h": "gemini-4-hydrogen",
    "hydrogen": "gemini-4-hydrogen",
    "gemini-4-hydrogen": "gemini-4-hydrogen",
    "4n": "gemini-4-neon",
    "neon": "gemini-4-neon",
    "gemini-4-neon": "gemini-4-neon",
    "4c": "gemini-4-carbon",
    "carbon": "gemini-4-carbon",
    "gemini-4-carbon": "gemini-4-carbon",
    "4a": "gemini-4-argon",
    "argon": "gemini-4-argon",
    "gemini-4-argon": "gemini-4-argon",
    "3.1pro": "gemini-3.1-pro-preview",
    "3.1-pro": "gemini-3.1-pro-preview",
    "3pro": "gemini-3.1-pro-preview",
    "pro": "gemini-3.1-pro-preview",
    "gemini-3.1-pro-preview": "gemini-3.1-pro-preview",
    "3flash": "gemini-3-flash-preview",
    "3-flash": "gemini-3-flash-preview",
    "flash": "gemini-3-flash-preview",
    "gemini-3-flash-preview": "gemini-3-flash-preview",
}

_MODEL_LABELS: dict[str, str] = {model_id: label for model_id, label, _ in MODEL_CATALOG}
_MODEL_SHORT_CODES: dict[str, str] = {model_id: short for model_id, _, short in MODEL_CATALOG}
_VALID_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,127}$")

DEFAULT_COOLDOWN_SECONDS = 5.0
DEFAULT_CONTEXT_ROUNDS = 10
DEFAULT_MAX_CONCURRENT = 3
DEFAULT_API_TIMEOUT_SECONDS = 60.0
DEFAULT_AISTUDIO_TIMEOUT_SECONDS = 90.0
DEFAULT_AISTUDIO_HEDGE_DELAY_SECONDS = 25.0
DEFAULT_VERTEX_429_COOLDOWN_SECONDS = 300.0
DEFAULT_SYSTEM_PROMPT = "你是一个友好、自然、乐于助人的中文聊天助手，回答简洁清晰。"


def model_display_label(model_id: str) -> str:
    """Return a concise human-readable label for a model ID."""
    return _MODEL_LABELS.get(model_id, model_id)


def model_short_code(model_id: str) -> str | None:
    """Return short code (e.g. '4h') if model is in the built-in catalog."""
    return _MODEL_SHORT_CODES.get(model_id)


def resolve_model_name(raw: str) -> str | None:
    """Resolve an alias (e.g. '4h', '4a') or valid model ID string."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    alias_hit = MODEL_ALIASES.get(cleaned.lower())
    if alias_hit is not None:
        return alias_hit
    if _VALID_MODEL_ID_RE.match(cleaned):
        return cleaned
    return None


def parse_model_list(raw: str) -> tuple[str, ...]:
    """Parse a comma/whitespace-separated model list, resolving aliases and deduplicating."""
    tokens = [tok for tok in re.split(r"[,，\s]+", raw.strip()) if tok]
    if not tokens:
        raise ValueError("模型列表不能为空")

    resolved: list[str] = []
    seen: set[str] = set()
    invalid: list[str] = []
    for tok in tokens:
        model_id = resolve_model_name(tok)
        if model_id is None:
            invalid.append(tok)
            continue
        if model_id not in seen:
            seen.add(model_id)
            resolved.append(model_id)

    if invalid:
        raise ValueError(f"包含无效的模型名称：{', '.join(invalid)}")
    if not resolved:
        raise ValueError("模型列表不能为空")
    return tuple(resolved)


@dataclass(frozen=True)
class Config:
    discord_token: str
    keys_dir: str = DEFAULT_KEYS_DIR
    models: tuple[str, ...] = DEFAULT_MODELS
    aistudio_models: tuple[str, ...] = DEFAULT_AISTUDIO_MODELS
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    context_rounds: int = DEFAULT_CONTEXT_ROUNDS
    max_concurrent: int = DEFAULT_MAX_CONCURRENT
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    system_prompt_is_custom: bool = False
    api_timeout_seconds: float = DEFAULT_API_TIMEOUT_SECONDS
    aistudio_timeout_seconds: float = DEFAULT_AISTUDIO_TIMEOUT_SECONDS
    aistudio_hedge_delay_seconds: float = DEFAULT_AISTUDIO_HEDGE_DELAY_SECONDS
    vertex_429_cooldown_seconds: float = DEFAULT_VERTEX_429_COOLDOWN_SECONDS
    admin_role_name: str = DEFAULT_ADMIN_ROLE_NAME
    runtime_settings_path: str = DEFAULT_RUNTIME_SETTINGS_PATH
    contexts_db_path: str = DEFAULT_CONTEXTS_DB_PATH
    liveliness_db_path: str = DEFAULT_LIVELINESS_DB_PATH
    group_profile_path: str = DEFAULT_GROUP_PROFILE_PATH
    persona_path: str = DEFAULT_PERSONA_PATH
    channel_context_limit: int = DEFAULT_CHANNEL_CONTEXT_LIMIT
    channel_context_max_chars: int = DEFAULT_CHANNEL_CONTEXT_MAX_CHARS
    channel_context_allowlist: tuple[int, ...] = ()
    affection_gain_per_chat: int = DEFAULT_AFFECTION_GAIN_PER_CHAT
    affection_daily_cap: int = DEFAULT_AFFECTION_DAILY_CAP
    reaction_probability: float = DEFAULT_REACTION_PROBABILITY
    reply_split_threshold: int = DEFAULT_REPLY_SPLIT_THRESHOLD
    reply_max_bubbles: int = DEFAULT_REPLY_MAX_BUBBLES
    reply_delay_max_seconds: float = DEFAULT_REPLY_DELAY_MAX_SECONDS
    reply_total_delay_max_seconds: float = DEFAULT_REPLY_TOTAL_DELAY_MAX_SECONDS
    memory_summary_interval_rounds: int = DEFAULT_MEMORY_SUMMARY_INTERVAL_ROUNDS
    memory_summary_buffer_rounds: int = DEFAULT_MEMORY_SUMMARY_BUFFER_ROUNDS
    memory_summary_ttl_days: int = DEFAULT_MEMORY_SUMMARY_TTL_DAYS
    summary_min_interval_seconds: float = DEFAULT_SUMMARY_MIN_INTERVAL_SECONDS
    group_profile_interval_hours: float = DEFAULT_GROUP_PROFILE_INTERVAL_HOURS
    group_profile_message_threshold: int = DEFAULT_GROUP_PROFILE_MESSAGE_THRESHOLD
    group_profile_min_messages: int = DEFAULT_GROUP_PROFILE_MIN_MESSAGES
    group_profile_max_chars: int = DEFAULT_GROUP_PROFILE_MAX_CHARS
    group_profile_ttl_hours: float = DEFAULT_GROUP_PROFILE_TTL_HOURS
    group_profile_channel_allowlist: tuple[int, ...] = ()

    @property
    def provider_models(self) -> dict[str, tuple[str, ...]]:
        """Return per-provider model order overrides."""
        return {"aistudio": self.aistudio_models}

    def __repr__(self) -> str:
        token_state = "***" if self.discord_token else ""
        return (
            f"Config(discord_token={token_state!r}, keys_dir={self.keys_dir!r}, "
            f"models={self.models!r}, aistudio_models={self.aistudio_models!r}, "
            f"cooldown_seconds={self.cooldown_seconds!r}, "
            f"context_rounds={self.context_rounds!r}, max_concurrent={self.max_concurrent!r}, "
            f"api_timeout_seconds={self.api_timeout_seconds!r}, "
            f"aistudio_timeout_seconds={self.aistudio_timeout_seconds!r}, "
            f"aistudio_hedge_delay_seconds={self.aistudio_hedge_delay_seconds!r}, "
            f"vertex_429_cooldown_seconds={self.vertex_429_cooldown_seconds!r}, "
            f"admin_role_name={self.admin_role_name!r})"
        )

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        require_token: bool = True,
    ) -> "Config":
        env = os.environ if environ is None else environ

        discord_token = env.get("DISCORD_TOKEN", "").strip()
        if require_token and not discord_token:
            raise ValueError("环境变量 DISCORD_TOKEN 未设置或为空")

        keys_dir = env.get("KEYS_DIR", "").strip() or DEFAULT_KEYS_DIR

        raw_models = env.get("MODELS", "").strip()
        if raw_models:
            models = parse_model_list(raw_models)
        else:
            models = DEFAULT_MODELS

        raw_aistudio_models = env.get("AISTUDIO_MODELS", "").strip()
        if raw_aistudio_models:
            aistudio_models = parse_model_list(raw_aistudio_models)
        else:
            aistudio_models = DEFAULT_AISTUDIO_MODELS

        cooldown_seconds = _parse_float(
            env.get("COOLDOWN_SECONDS"),
            default=DEFAULT_COOLDOWN_SECONDS,
            name="COOLDOWN_SECONDS",
            min_value=0.0,
        )
        context_rounds = _parse_int(
            env.get("CONTEXT_ROUNDS"),
            default=DEFAULT_CONTEXT_ROUNDS,
            name="CONTEXT_ROUNDS",
            min_value=0,
        )
        max_concurrent = _parse_int(
            env.get("MAX_CONCURRENT"),
            default=DEFAULT_MAX_CONCURRENT,
            name="MAX_CONCURRENT",
            min_value=1,
        )
        api_timeout_seconds = _parse_float(
            env.get("API_TIMEOUT_SECONDS"),
            default=DEFAULT_API_TIMEOUT_SECONDS,
            name="API_TIMEOUT_SECONDS",
            min_value=1.0,
        )
        aistudio_timeout_seconds = _parse_float(
            env.get("AISTUDIO_TIMEOUT_SECONDS"),
            default=DEFAULT_AISTUDIO_TIMEOUT_SECONDS,
            name="AISTUDIO_TIMEOUT_SECONDS",
            min_value=1.0,
        )
        aistudio_hedge_delay_seconds = _parse_float(
            env.get("AISTUDIO_HEDGE_DELAY_SECONDS"),
            default=DEFAULT_AISTUDIO_HEDGE_DELAY_SECONDS,
            name="AISTUDIO_HEDGE_DELAY_SECONDS",
            min_value=0.0,
        )
        vertex_429_cooldown_seconds = _parse_float(
            env.get("VERTEX_429_COOLDOWN_SECONDS"),
            default=DEFAULT_VERTEX_429_COOLDOWN_SECONDS,
            name="VERTEX_429_COOLDOWN_SECONDS",
            min_value=0.0,
        )

        raw_system_prompt = env.get("SYSTEM_PROMPT", "").strip()
        system_prompt = raw_system_prompt or DEFAULT_SYSTEM_PROMPT
        system_prompt_is_custom = bool(
            raw_system_prompt and raw_system_prompt != DEFAULT_SYSTEM_PROMPT
        )
        admin_role_name = env.get("ADMIN_ROLE_NAME", "").strip() or DEFAULT_ADMIN_ROLE_NAME
        runtime_settings_path = (
            env.get("RUNTIME_SETTINGS_PATH", "").strip() or DEFAULT_RUNTIME_SETTINGS_PATH
        )
        contexts_db_path = (
            env.get("CONTEXTS_DB_PATH", "").strip() or DEFAULT_CONTEXTS_DB_PATH
        )
        liveliness_db_path = (
            env.get("LIVELINESS_DB_PATH", "").strip() or DEFAULT_LIVELINESS_DB_PATH
        )
        group_profile_path = (
            env.get("GROUP_PROFILE_PATH", "").strip() or DEFAULT_GROUP_PROFILE_PATH
        )
        persona_path = env.get("PERSONA_PATH", "").strip() or DEFAULT_PERSONA_PATH
        channel_context_limit = _parse_int(
            env.get("CHANNEL_CONTEXT_LIMIT"),
            default=DEFAULT_CHANNEL_CONTEXT_LIMIT,
            name="CHANNEL_CONTEXT_LIMIT",
            min_value=0,
        )
        if channel_context_limit > 25:
            channel_context_limit = 25
        channel_context_max_chars = _parse_int(
            env.get("CHANNEL_CONTEXT_MAX_CHARS"),
            default=DEFAULT_CHANNEL_CONTEXT_MAX_CHARS,
            name="CHANNEL_CONTEXT_MAX_CHARS",
            min_value=100,
        )
        if channel_context_max_chars > 4000:
            channel_context_max_chars = 4000
        channel_context_allowlist = _parse_id_list(
            env.get("CHANNEL_CONTEXT_ALLOWLIST"),
            name="CHANNEL_CONTEXT_ALLOWLIST",
        )
        affection_gain_per_chat = _parse_int(
            env.get("AFFECTION_GAIN_PER_CHAT"),
            default=DEFAULT_AFFECTION_GAIN_PER_CHAT,
            name="AFFECTION_GAIN_PER_CHAT",
            min_value=0,
        )
        affection_daily_cap = _parse_int(
            env.get("AFFECTION_DAILY_CAP"),
            default=DEFAULT_AFFECTION_DAILY_CAP,
            name="AFFECTION_DAILY_CAP",
            min_value=0,
        )
        reaction_probability = _parse_float(
            env.get("REACTION_PROBABILITY"),
            default=DEFAULT_REACTION_PROBABILITY,
            name="REACTION_PROBABILITY",
            min_value=0.0,
        )
        if reaction_probability > 1.0:
            raise ValueError("环境变量 REACTION_PROBABILITY 不能大于 1.0")
        reply_split_threshold = _parse_int(
            env.get("REPLY_SPLIT_THRESHOLD"),
            default=DEFAULT_REPLY_SPLIT_THRESHOLD,
            name="REPLY_SPLIT_THRESHOLD",
            min_value=0,
        )
        reply_max_bubbles = _parse_int(
            env.get("REPLY_MAX_BUBBLES"),
            default=DEFAULT_REPLY_MAX_BUBBLES,
            name="REPLY_MAX_BUBBLES",
            min_value=1,
        )
        if reply_max_bubbles > 6:
            reply_max_bubbles = 6
        reply_delay_max_seconds = _parse_float(
            env.get("REPLY_DELAY_MAX_SECONDS"),
            default=DEFAULT_REPLY_DELAY_MAX_SECONDS,
            name="REPLY_DELAY_MAX_SECONDS",
            min_value=0.0,
        )
        if reply_delay_max_seconds > 5.0:
            reply_delay_max_seconds = 5.0
        reply_total_delay_max_seconds = _parse_float(
            env.get("REPLY_TOTAL_DELAY_MAX_SECONDS"),
            default=DEFAULT_REPLY_TOTAL_DELAY_MAX_SECONDS,
            name="REPLY_TOTAL_DELAY_MAX_SECONDS",
            min_value=0.0,
        )
        if reply_total_delay_max_seconds > 10.0:
            reply_total_delay_max_seconds = 10.0

        memory_summary_interval_rounds = _parse_int(
            env.get("MEMORY_SUMMARY_INTERVAL_ROUNDS"),
            default=DEFAULT_MEMORY_SUMMARY_INTERVAL_ROUNDS,
            name="MEMORY_SUMMARY_INTERVAL_ROUNDS",
            min_value=0,
        )
        memory_summary_buffer_rounds = _parse_int(
            env.get("MEMORY_SUMMARY_BUFFER_ROUNDS"),
            default=DEFAULT_MEMORY_SUMMARY_BUFFER_ROUNDS,
            name="MEMORY_SUMMARY_BUFFER_ROUNDS",
            min_value=5,
        )
        if memory_summary_buffer_rounds > 100:
            memory_summary_buffer_rounds = 100
        memory_summary_ttl_days = _parse_int(
            env.get("MEMORY_SUMMARY_TTL_DAYS"),
            default=DEFAULT_MEMORY_SUMMARY_TTL_DAYS,
            name="MEMORY_SUMMARY_TTL_DAYS",
            min_value=1,
        )
        if memory_summary_ttl_days > 365:
            memory_summary_ttl_days = 365
        summary_min_interval_seconds = _parse_float(
            env.get("SUMMARY_MIN_INTERVAL_SECONDS"),
            default=DEFAULT_SUMMARY_MIN_INTERVAL_SECONDS,
            name="SUMMARY_MIN_INTERVAL_SECONDS",
            min_value=0.0,
        )
        group_profile_interval_hours = _parse_float(
            env.get("GROUP_PROFILE_INTERVAL_HOURS"),
            default=DEFAULT_GROUP_PROFILE_INTERVAL_HOURS,
            name="GROUP_PROFILE_INTERVAL_HOURS",
            min_value=0.0,
        )
        group_profile_message_threshold = _parse_int(
            env.get("GROUP_PROFILE_MESSAGE_THRESHOLD"),
            default=DEFAULT_GROUP_PROFILE_MESSAGE_THRESHOLD,
            name="GROUP_PROFILE_MESSAGE_THRESHOLD",
            min_value=0,
        )
        group_profile_min_messages = _parse_int(
            env.get("GROUP_PROFILE_MIN_MESSAGES"),
            default=DEFAULT_GROUP_PROFILE_MIN_MESSAGES,
            name="GROUP_PROFILE_MIN_MESSAGES",
            min_value=1,
        )
        group_profile_max_chars = _parse_int(
            env.get("GROUP_PROFILE_MAX_CHARS"),
            default=DEFAULT_GROUP_PROFILE_MAX_CHARS,
            name="GROUP_PROFILE_MAX_CHARS",
            min_value=100,
        )
        if group_profile_max_chars > 600:
            group_profile_max_chars = 600
        group_profile_ttl_hours = _parse_float(
            env.get("GROUP_PROFILE_TTL_HOURS"),
            default=DEFAULT_GROUP_PROFILE_TTL_HOURS,
            name="GROUP_PROFILE_TTL_HOURS",
            min_value=1.0,
        )
        group_profile_channel_allowlist = _parse_id_list(
            env.get("GROUP_PROFILE_CHANNEL_ALLOWLIST"),
            name="GROUP_PROFILE_CHANNEL_ALLOWLIST",
        )

        return cls(
            discord_token=discord_token,
            keys_dir=keys_dir,
            models=models,
            aistudio_models=aistudio_models,
            cooldown_seconds=cooldown_seconds,
            context_rounds=context_rounds,
            max_concurrent=max_concurrent,
            system_prompt=system_prompt,
            system_prompt_is_custom=system_prompt_is_custom,
            api_timeout_seconds=api_timeout_seconds,
            aistudio_timeout_seconds=aistudio_timeout_seconds,
            aistudio_hedge_delay_seconds=aistudio_hedge_delay_seconds,
            vertex_429_cooldown_seconds=vertex_429_cooldown_seconds,
            admin_role_name=admin_role_name,
            runtime_settings_path=runtime_settings_path,
            contexts_db_path=contexts_db_path,
            liveliness_db_path=liveliness_db_path,
            group_profile_path=group_profile_path,
            persona_path=persona_path,
            channel_context_limit=channel_context_limit,
            channel_context_max_chars=channel_context_max_chars,
            channel_context_allowlist=channel_context_allowlist,
            affection_gain_per_chat=affection_gain_per_chat,
            affection_daily_cap=affection_daily_cap,
            reaction_probability=reaction_probability,
            reply_split_threshold=reply_split_threshold,
            reply_max_bubbles=reply_max_bubbles,
            reply_delay_max_seconds=reply_delay_max_seconds,
            reply_total_delay_max_seconds=reply_total_delay_max_seconds,
            memory_summary_interval_rounds=memory_summary_interval_rounds,
            memory_summary_buffer_rounds=memory_summary_buffer_rounds,
            memory_summary_ttl_days=memory_summary_ttl_days,
            summary_min_interval_seconds=summary_min_interval_seconds,
            group_profile_interval_hours=group_profile_interval_hours,
            group_profile_message_threshold=group_profile_message_threshold,
            group_profile_min_messages=group_profile_min_messages,
            group_profile_max_chars=group_profile_max_chars,
            group_profile_ttl_hours=group_profile_ttl_hours,
            group_profile_channel_allowlist=group_profile_channel_allowlist,
        )


def _parse_int(raw: str | None, *, default: int, name: str, min_value: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是整数") from exc
    if value < min_value:
        raise ValueError(f"环境变量 {name} 不能小于 {min_value}")
    return value


def _parse_float(raw: str | None, *, default: float, name: str, min_value: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是数字") from exc
    if value < min_value:
        raise ValueError(f"环境变量 {name} 不能小于 {min_value}")
    return value


def _parse_id_list(raw: str | None, *, name: str) -> tuple[int, ...]:
    if raw is None or not raw.strip():
        return ()
    ids: list[int] = []
    seen: set[int] = set()
    for tok in re.split(r"[,，\s]+", raw.strip()):
        if not tok:
            continue
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(f"环境变量 {name} 必须是逗号分隔的频道 ID 整数") from exc
        if val <= 0:
            raise ValueError(f"环境变量 {name} 中的频道 ID 必须为正整数")
        if val not in seen:
            seen.add(val)
            ids.append(val)
    return tuple(ids)
