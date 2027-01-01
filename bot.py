"""Discord chat bot entry point backed by Vertex AI Express Mode."""

from __future__ import annotations

import asyncio
from datetime import datetime
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import aiohttp
import discord
from discord import app_commands

from config import (
    MODEL_CATALOG,
    Config,
    model_display_label,
    model_short_code,
    parse_model_list,
)
from keys import KeyPool, KeyPoolError
from memory import (
    CATEGORY_LABELS,
    GroupMessageBuffer,
    GroupProfileStore,
    GroupSample,
    LivelinessStore,
    SUMMARY_CATEGORY_LABELS,
    SelfFitManager,
    attribute_memory_for_shared_pool,
    extract_memory_candidates,
    guild_memory_scope_id,
    sanitize_speaker_tag,
)
from persona import PersonaLoader, build_system_prompt
from state import ContextStore, CooldownTracker, RuntimeRoutingStore
from utils import (
    MAX_IMAGE_BYTES,
    MAX_REPLY_LEN,
    USAGE_HINT,
    build_inline_data_part,
    compute_typing_delay,
    filter_image_attachments,
    format_channel_context,
    has_admin_role,
    pick_reaction_emoji,
    should_trigger,
    split_message,
    split_natural_bubbles,
    strip_bot_mention,
)
from vertex import VertexAllFailedError, VertexClient

logger = logging.getLogger("chatbot")

AUTO_KEY_VALUE = "__auto__"
CHAT_ALLOWED_MENTIONS = discord.AllowedMentions(
    users=True,
    roles=False,
    everyone=False,
    replied_user=True,
)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("discord.http").setLevel(logging.WARNING)
    logging.getLogger("discord.gateway").setLevel(logging.WARNING)


def build_intents() -> discord.Intents:
    intents = discord.Intents.none()
    intents.guilds = True
    intents.guild_messages = True
    intents.dm_messages = True
    intents.message_content = True
    return intents


def _format_model_line(idx: int, model: str) -> str:
    short = model_short_code(model)
    if short:
        return f"{idx}. `{model}`（{short}）"
    return f"{idx}. `{model}`"


def _catalog_model_ids(active_models: tuple[str, ...]) -> list[str]:
    ordered: list[str] = [item[0] for item in MODEL_CATALOG]
    seen = set(ordered)
    for model in active_models:
        if model not in seen:
            seen.add(model)
            ordered.append(model)
    return ordered[:25]


def _format_key_tag(entry: Any) -> str:
    provider_label = "AI Studio" if entry.provider == "aistudio" else (
        "快速V" if entry.provider == "vertex" else entry.provider
    )
    tier_label = "兜底" if entry.fallback else "主线路"
    return f"{provider_label}·{tier_label}"


def _resolve_interaction_guild_id(interaction: Any) -> int | None:
    """Return guild ID for guild slash interactions, or None for DM interactions."""
    guild = getattr(interaction, "guild", None)
    if guild is not None and getattr(guild, "id", None) is not None:
        return int(guild.id)
    gid = getattr(interaction, "guild_id", None)
    if gid is not None:
        return int(gid)
    return None


def _format_shared_history_user_text(
    speaker_name: str,
    user_id: int,
    channel_name: str | None,
    text: str,
) -> str:
    """Tag a guild user turn with speaker and channel for cross-channel shared history."""
    safe_speaker = sanitize_speaker_tag(speaker_name)
    raw_ch = str(channel_name or "").replace("\r", " ").replace("\n", " ")
    safe_ch = raw_ch.replace("[", "").replace("]", "").strip()[:24]
    if safe_ch:
        return f"[{safe_speaker} (id:{user_id}) #{safe_ch}] {text}"
    return f"[{safe_speaker} (id:{user_id})] {text}"


def render_admin_panel_text(bot: "ChatBot", notice: str | None = None) -> str:
    """Build the admin panel text (never exposes any API key or Discord token)."""
    routing = bot.routing
    key_lines: list[str] = []
    for idx, entry in enumerate(bot.key_pool.entries, start=1):
        status_label = "已失效(401)" if entry.disabled else "可用"
        tag = _format_key_tag(entry)
        selected_mark = " ⭐当前指定" if routing.selected_project_id == entry.project_id else ""
        key_lines.append(f"{idx}. `{entry.project_id}` [{tag}] — {status_label}{selected_mark}")

    model_lines = [
        _format_model_line(idx, model)
        for idx, model in enumerate(routing.models, start=1)
    ]

    header = f"**管理员路由控制面板**（仅限「{bot.config.admin_role_name}」身份组）"
    notice_block = f"> {notice}\n\n" if notice else ""
    rotation_label = "开启" if routing.rotation_enabled else "关闭"
    selected_label = (
        f"`{routing.selected_project_id}`"
        if routing.selected_project_id is not None
        else "自动（未固定单 Key）"
    )
    ch_ctx_label = (
        f"开启（最近 {bot.config.channel_context_limit} 条）"
        if routing.channel_context_enabled and bot.config.channel_context_limit > 0
        else "关闭"
    )
    group_profile_label = bot.group_profiles.format_status_line(
        pending_messages=bot.self_fit.group_buffer.pending_count,
        message_threshold=bot.config.group_profile_message_threshold,
    )

    aistudio_order_block = ""
    if routing.provider_models.get("aistudio"):
        aistudio_effective = routing.models_for_provider("aistudio")
        if len(routing.models) == 1:
            aistudio_order_block = (
                f"\n\n**AI Studio (pg) 模型顺序**：已固定单模型 `{aistudio_effective[0]}`"
            )
        else:
            aistudio_order_block = "\n\n**AI Studio (pg) 模型顺序**：" + " → ".join(
                f"`{m}`" for m in aistudio_effective
            )

    vertex_cooldown_line = ""
    if bot.vertex is not None:
        cooling_count = bot.vertex.active_vertex_cooldown_count()
        if cooling_count > 0:
            vertex_cooldown_line = f"**快速V 429 冷却中组合**：{cooling_count} 个\n"

    return (
        f"{header}\n\n"
        f"{notice_block}"
        f"**当前 Key 策略**：{routing.strategy_summary(include_project_id=True)}\n"
        f"**手动指定 Key**：{selected_label}\n"
        f"**Key 轮询开关**：{rotation_label}\n"
        f"{vertex_cooldown_line}"
        f"**频道围观上下文**：{ch_ctx_label}\n"
        f"**群风格画像**：{group_profile_label}\n"
        f"**Key 池列表**（可用 {bot.key_pool.active_count} / 总计 {bot.key_pool.total_count}）：\n"
        + "\n".join(key_lines)
        + "\n\n**当前模型优先级列表**（按顺序调用与降级）：\n"
        + "\n".join(model_lines)
        + aistudio_order_block
    )


class ModelOrderModal(discord.ui.Modal, title="自定义模型顺序"):
    """Modal allowing admins to enter an exact ordered list of models or aliases."""

    models_input: discord.ui.TextInput[Any] = discord.ui.TextInput(
        label="模型列表（逗号分隔，支持简写 4h/4n/4c/4a）",
        style=discord.TextStyle.paragraph,
        placeholder="例如：4h, 4n, 4c, 4a, 3.1pro, 3flash",
        required=True,
        max_length=500,
    )

    def __init__(self, bot: "ChatBot") -> None:
        super().__init__()
        self.bot = bot
        self.models_input.default = ", ".join(bot.routing.models)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        if not has_admin_role(interaction.user, self.bot.config.admin_role_name):
            await interaction.response.send_message(
                f"权限不足：仅拥有「{self.bot.config.admin_role_name}」身份组的成员可以使用此功能。",
                ephemeral=True,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        raw_value = str(self.models_input.value or "")
        try:
            parsed = parse_model_list(raw_value)
        except ValueError as exc:
            await interaction.response.send_message(
                f"设置失败：{exc}\n支持简写：`4h`、`4n`、`4c`、`4a`、`3.1pro`、`3flash` 或完整模型 ID。",
                ephemeral=True,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        self.bot.routing.set_models(parsed)
        logger.info(
            "admin_update user_id=%s channel_id=%s action=set_models models=%s",
            interaction.user.id,
            interaction.channel_id or 0,
            ",".join(parsed),
        )
        new_view = AdminControlView(self.bot)
        content = render_admin_panel_text(
            self.bot,
            notice=f"已更新模型顺序（共 {len(parsed)} 个，优先 `{parsed[0]}`）。",
        )
        try:
            await interaction.response.edit_message(
                content=content,
                view=new_view,
                allowed_mentions=discord.AllowedMentions.none(),
            )
        except (discord.HTTPException, AttributeError):
            await interaction.response.send_message(
                content,
                view=new_view,
                ephemeral=True,
                allowed_mentions=discord.AllowedMentions.none(),
            )


class AdminControlView(discord.ui.View):
    """Interactive control panel restricted to the admin role (管理员)."""

    def __init__(self, bot: "ChatBot", *, timeout: float | None = 300.0) -> None:
        super().__init__(timeout=timeout)
        self.bot = bot
        self._build_items()

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if has_admin_role(interaction.user, self.bot.config.admin_role_name):
            return True
        logger.warning(
            "admin_denied user_id=%s channel_id=%s source=view",
            interaction.user.id,
            interaction.channel_id or 0,
        )
        await interaction.response.send_message(
            f"权限不足：仅拥有「{self.bot.config.admin_role_name}」身份组的成员可以使用此控制面板。",
            ephemeral=True,
            allowed_mentions=discord.AllowedMentions.none(),
        )
        return False

    def _build_items(self) -> None:
        self.clear_items()
        routing = self.bot.routing

        # Row 0: Manual Key selector (never exposes API keys; only PROJECT_ID & status)
        key_options: list[discord.SelectOption] = [
            discord.SelectOption(
                label="自动（不指定具体 Key）",
                value=AUTO_KEY_VALUE,
                description="由轮询开关决定自动轮询或使用首个可用 Key",
                default=(routing.selected_project_id is None),
            )
        ]
        for idx, entry in enumerate(self.bot.key_pool.entries[:24], start=1):
            status = "已失效" if entry.disabled else "可用"
            tag = _format_key_tag(entry)
            key_options.append(
                discord.SelectOption(
                    label=f"#{idx} {entry.project_id}"[:100],
                    value=entry.project_id[:100],
                    description=f"{tag} · 状态：{status}"[:100],
                    default=(routing.selected_project_id == entry.project_id),
                )
            )

        key_select: discord.ui.Select[Any] = discord.ui.Select(
            placeholder="选择调用的 Key（自动或手动指定）",
            min_values=1,
            max_values=1,
            options=key_options,
            row=0,
        )
        key_select.callback = self._on_select_key
        self.key_select = key_select
        self.add_item(key_select)

        # Row 1: Priority #1 model selector
        catalog_ids = _catalog_model_ids(routing.models)
        current_primary = routing.models[0]
        priority_options = [
            discord.SelectOption(
                label=model_display_label(model_id)[:100],
                value=model_id,
                description=model_id[:100],
                default=(model_id == current_primary),
            )
            for model_id in catalog_ids
        ]
        priority_select: discord.ui.Select[Any] = discord.ui.Select(
            placeholder="设置第一优先模型（置顶）",
            min_values=1,
            max_values=1,
            options=priority_options,
            row=1,
        )
        priority_select.callback = self._on_select_priority
        self.priority_select = priority_select
        self.add_item(priority_select)

        # Row 2: Active model list multi-selector
        active_set = set(routing.models)
        multi_options = [
            discord.SelectOption(
                label=model_display_label(model_id)[:100],
                value=model_id,
                description=model_id[:100],
                default=(model_id in active_set),
            )
            for model_id in catalog_ids
        ]
        models_select: discord.ui.Select[Any] = discord.ui.Select(
            placeholder="多选启用的模型列表（至少 1 个，含 4a/4c/4n/4h）",
            min_values=1,
            max_values=len(multi_options),
            options=multi_options,
            row=2,
        )
        models_select.callback = self._on_select_models
        self.models_select = models_select
        self.add_item(models_select)

        # Row 3: Action buttons
        rot_btn: discord.ui.Button[Any] = discord.ui.Button(
            label="轮询：开启" if routing.rotation_enabled else "轮询：关闭",
            style=(
                discord.ButtonStyle.success
                if routing.rotation_enabled
                else discord.ButtonStyle.danger
            ),
            row=3,
        )
        rot_btn.callback = self._on_toggle_rotation
        self.rotation_button = rot_btn
        self.add_item(rot_btn)

        order_btn: discord.ui.Button[Any] = discord.ui.Button(
            label="自定义模型顺序",
            style=discord.ButtonStyle.primary,
            row=3,
        )
        order_btn.callback = self._on_open_order_modal
        self.order_button = order_btn
        self.add_item(order_btn)

        restore_btn: discord.ui.Button[Any] = discord.ui.Button(
            label=f"恢复失效 Key ({self.bot.key_pool.disabled_count})",
            style=discord.ButtonStyle.secondary,
            disabled=(self.bot.key_pool.disabled_count == 0),
            row=3,
        )
        restore_btn.callback = self._on_restore_keys
        self.restore_button = restore_btn
        self.add_item(restore_btn)

        reset_btn: discord.ui.Button[Any] = discord.ui.Button(
            label="恢复默认",
            style=discord.ButtonStyle.secondary,
            row=3,
        )
        reset_btn.callback = self._on_reset_defaults
        self.reset_button = reset_btn
        self.add_item(reset_btn)

        # Row 4: Ambient channel context toggle + group profile inspection/clear
        ch_ctx_on = routing.channel_context_enabled and self.bot.config.channel_context_limit > 0
        ch_ctx_btn: discord.ui.Button[Any] = discord.ui.Button(
            label="围观群聊：开启" if ch_ctx_on else "围观群聊：关闭",
            style=(
                discord.ButtonStyle.success
                if ch_ctx_on
                else discord.ButtonStyle.secondary
            ),
            disabled=(self.bot.config.channel_context_limit <= 0),
            row=4,
        )
        ch_ctx_btn.callback = self._on_toggle_channel_context
        self.channel_context_button = ch_ctx_btn
        self.add_item(ch_ctx_btn)

        view_gp_btn: discord.ui.Button[Any] = discord.ui.Button(
            label="查看群画像",
            style=discord.ButtonStyle.primary,
            row=4,
        )
        view_gp_btn.callback = self._on_view_group_profile
        self.view_group_profile_button = view_gp_btn
        self.add_item(view_gp_btn)

        has_gp = self.bot.group_profiles.get_raw() is not None
        clear_gp_btn: discord.ui.Button[Any] = discord.ui.Button(
            label="清空群画像",
            style=discord.ButtonStyle.danger,
            disabled=(not has_gp),
            row=4,
        )
        clear_gp_btn.callback = self._on_clear_group_profile
        self.clear_group_profile_button = clear_gp_btn
        self.add_item(clear_gp_btn)

    async def _refresh(self, interaction: discord.Interaction, notice: str) -> None:
        self._build_items()
        await interaction.response.edit_message(
            content=render_admin_panel_text(self.bot, notice=notice),
            view=self,
            allowed_mentions=discord.AllowedMentions.none(),
        )

    async def _on_select_key(self, interaction: discord.Interaction) -> None:
        chosen = self.key_select.values[0]
        if chosen == AUTO_KEY_VALUE:
            self.bot.routing.set_selected_key(None)
            notice = "已切换为自动选择 Key。"
            target_log = "auto"
        else:
            self.bot.routing.set_selected_key(chosen)
            notice = f"已指定调用 Key：`{chosen}`。"
            target_log = chosen
        logger.info(
            "admin_update user_id=%s channel_id=%s action=select_key target=%s rotation=%s",
            interaction.user.id,
            interaction.channel_id or 0,
            target_log,
            self.bot.routing.rotation_enabled,
        )
        await self._refresh(interaction, notice)

    async def _on_select_priority(self, interaction: discord.Interaction) -> None:
        chosen = self.priority_select.values[0]
        self.bot.routing.set_priority_model(chosen)
        logger.info(
            "admin_update user_id=%s channel_id=%s action=set_priority model=%s",
            interaction.user.id,
            interaction.channel_id or 0,
            chosen,
        )
        await self._refresh(interaction, f"已将 `{chosen}` 设为第一优先模型。")

    async def _on_select_models(self, interaction: discord.Interaction) -> None:
        chosen_list = list(self.models_select.values)
        catalog_ids = _catalog_model_ids(self.bot.routing.models)
        self.bot.routing.apply_multiselect_models(chosen_list, catalog_ids)
        logger.info(
            "admin_update user_id=%s channel_id=%s action=select_models models=%s",
            interaction.user.id,
            interaction.channel_id or 0,
            ",".join(self.bot.routing.models),
        )
        await self._refresh(
            interaction,
            f"已更新启用模型列表（共 {len(self.bot.routing.models)} 个，优先 `{self.bot.routing.models[0]}`）。",
        )

    async def _on_toggle_rotation(self, interaction: discord.Interaction) -> None:
        enabled = self.bot.routing.toggle_rotation()
        logger.info(
            "admin_update user_id=%s channel_id=%s action=toggle_rotation rotation=%s",
            interaction.user.id,
            interaction.channel_id or 0,
            enabled,
        )
        await self._refresh(
            interaction,
            "已开启 Key 轮询。" if enabled else "已关闭 Key 轮询。",
        )

    async def _on_open_order_modal(self, interaction: discord.Interaction) -> None:
        await interaction.response.send_modal(ModelOrderModal(self.bot))

    async def _on_restore_keys(self, interaction: discord.Interaction) -> None:
        restored = self.bot.key_pool.restore_all()
        logger.info(
            "admin_update user_id=%s channel_id=%s action=restore_keys restored=%d",
            interaction.user.id,
            interaction.channel_id or 0,
            restored,
        )
        await self._refresh(
            interaction,
            f"已恢复 {restored} 把失效 Key。" if restored else "当前没有失效的 Key。",
        )

    async def _on_reset_defaults(self, interaction: discord.Interaction) -> None:
        self.bot.routing.reset_defaults()
        logger.info(
            "admin_update user_id=%s channel_id=%s action=reset_defaults",
            interaction.user.id,
            interaction.channel_id or 0,
        )
        await self._refresh(interaction, "已恢复默认模型列表与 Key 轮询策略。")

    async def _on_toggle_channel_context(self, interaction: discord.Interaction) -> None:
        enabled = self.bot.routing.toggle_channel_context()
        logger.info(
            "admin_update user_id=%s channel_id=%s action=toggle_channel_context enabled=%s",
            interaction.user.id,
            interaction.channel_id or 0,
            enabled,
        )
        await self._refresh(
            interaction,
            "已开启频道近期群聊围观上下文。" if enabled else "已关闭频道近期群聊围观上下文。",
        )

    async def _on_view_group_profile(self, interaction: discord.Interaction) -> None:
        if not has_admin_role(interaction.user, self.bot.config.admin_role_name):
            logger.warning(
                "admin_denied user_id=%s channel_id=%s source=view_group_profile",
                interaction.user.id,
                interaction.channel_id or 0,
            )
            await interaction.response.send_message(
                f"权限不足：仅拥有「{self.bot.config.admin_role_name}」身份组的成员可以使用此功能。",
                ephemeral=True,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        detail = self.bot.group_profiles.format_for_admin(
            pending_messages=self.bot.self_fit.group_buffer.pending_count,
            message_threshold=self.bot.config.group_profile_message_threshold,
        )
        await interaction.response.send_message(
            detail,
            ephemeral=True,
            allowed_mentions=discord.AllowedMentions.none(),
        )

    async def _on_clear_group_profile(self, interaction: discord.Interaction) -> None:
        if not has_admin_role(interaction.user, self.bot.config.admin_role_name):
            logger.warning(
                "admin_denied user_id=%s channel_id=%s source=clear_group_profile",
                interaction.user.id,
                interaction.channel_id or 0,
            )
            await interaction.response.send_message(
                f"权限不足：仅拥有「{self.bot.config.admin_role_name}」身份组的成员可以使用此功能。",
                ephemeral=True,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            return

        cleared = self.bot.group_profiles.clear()
        logger.info(
            "admin_update user_id=%s channel_id=%s action=clear_group_profile cleared=%s",
            interaction.user.id,
            interaction.channel_id or 0,
            cleared,
        )
        await self._refresh(
            interaction,
            "已清空群风格画像。" if cleared else "当前暂无群风格画像。",
        )


class ChatBot(discord.Client):
    """Discord client handling mentions, replies, DMs, and slash commands."""

    def __init__(
        self,
        config: Config,
        key_pool: KeyPool,
        *,
        runtime_settings_path: str | Path | None = None,
        contexts_db_path: str | Path | None = None,
        liveliness_db_path: str | Path | None = None,
        group_profile_path: str | Path | None = None,
        persona_path: str | Path | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now_fn: Callable[[], datetime] | None = None,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(
            intents=build_intents(),
            allowed_mentions=CHAT_ALLOWED_MENTIONS,
        )
        self.config = config
        self.key_pool = key_pool
        self.routing = RuntimeRoutingStore(
            default_models=config.models,
            provider_models=config.provider_models,
            settings_path=runtime_settings_path,
            valid_project_ids=[entry.project_id for entry in key_pool.entries],
        )
        self.contexts = ContextStore(
            max_rounds=config.context_rounds,
            db_path=contexts_db_path,
        )
        self.persona_loader = PersonaLoader(
            persona_path if persona_path is not None else config.persona_path
        )
        self.liveliness = LivelinessStore(
            db_path=liveliness_db_path,
            affection_gain_per_chat=config.affection_gain_per_chat,
            affection_daily_cap=config.affection_daily_cap,
            now_fn=now_fn,
        )
        self.group_profiles = GroupProfileStore(
            path=group_profile_path,
            max_chars=config.group_profile_max_chars,
            ttl_hours=config.group_profile_ttl_hours,
            now_fn=now_fn,
        )
        self.cooldowns = CooldownTracker(cooldown_seconds=config.cooldown_seconds)
        self.tree = app_commands.CommandTree(self)
        self.http_session: aiohttp.ClientSession | None = None
        self.vertex: VertexClient | None = None
        self._sleep = sleep_fn
        self._now_fn = now_fn
        self._rng = rng or random.Random()
        self.self_fit = SelfFitManager(
            liveliness=self.liveliness,
            group_profile_store=self.group_profiles,
            vertex_getter=lambda: self.vertex,
            memory_summary_interval_rounds=config.memory_summary_interval_rounds,
            memory_summary_buffer_rounds=config.memory_summary_buffer_rounds,
            memory_summary_ttl_days=config.memory_summary_ttl_days,
            summary_min_interval_seconds=config.summary_min_interval_seconds,
            group_profile_interval_hours=config.group_profile_interval_hours,
            group_profile_message_threshold=config.group_profile_message_threshold,
            group_profile_min_messages=config.group_profile_min_messages,
            group_profile_channel_allowlist=config.group_profile_channel_allowlist,
            clock=clock,
            now_fn=now_fn,
        )
        self._session_locks: dict[tuple[int, int], asyncio.Lock] = {}
        self._ready_logged = False
        self._register_commands()

    def _register_commands(self) -> None:
        @self.tree.command(
            name="重置",
            description="清空对话上下文（群内为全服共享仅管理员可清，私信清空个人）",
        )
        async def reset_command(interaction: discord.Interaction) -> None:
            channel_id = interaction.channel_id or 0
            user_id = interaction.user.id
            guild_id = _resolve_interaction_guild_id(interaction)

            if guild_id is not None:
                if not has_admin_role(interaction.user, self.config.admin_role_name):
                    logger.warning(
                        "admin_denied user_id=%s channel_id=%s source=reset",
                        user_id,
                        channel_id,
                    )
                    await interaction.response.send_message(
                        f"权限不足：全服共享对话上下文仅限拥有「{self.config.admin_role_name}」身份组的成员清空。",
                        ephemeral=True,
                        allowed_mentions=discord.AllowedMentions.none(),
                    )
                    return

                self.contexts.clear_guild(guild_id)
                logger.info(
                    "context_reset scope=guild guild_id=%s user_id=%s channel_id=%s",
                    guild_id,
                    user_id,
                    channel_id,
                )
                await interaction.response.send_message(
                    "已清空本服务器的全服共享对话上下文。",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return

            self.contexts.clear(channel_id, user_id)
            logger.info(
                "context_reset scope=dm user_id=%s channel_id=%s", user_id, channel_id
            )
            await interaction.response.send_message(
                "已清空你在当前私信的对话上下文。",
                allowed_mentions=discord.AllowedMentions.none(),
            )

        @self.tree.command(name="状态", description="查看当前模型顺序、Key 池与冷却设置")
        async def status_command(interaction: discord.Interaction) -> None:
            models_lines = "\n".join(
                _format_model_line(idx, model)
                for idx, model in enumerate(self.routing.models, start=1)
            )
            cooldown_str = f"{self.config.cooldown_seconds:g}"
            strategy_str = self.routing.strategy_summary(include_project_id=False)
            if self.key_pool.fallback_entries:
                pool_str = (
                    f"可用 {self.key_pool.active_count} / 总计 {self.key_pool.total_count}"
                    f"（主线路 {self.key_pool.primary_active_count}/{len(self.key_pool.primary_entries)}，"
                    f"兜底 {self.key_pool.fallback_active_count}/{len(self.key_pool.fallback_entries)}）"
                )
            else:
                pool_str = f"可用 {self.key_pool.active_count} / 总计 {self.key_pool.total_count}"
            ch_ctx_str = (
                f"开启（最近 {self.config.channel_context_limit} 条 / ≤{self.config.channel_context_max_chars} 字）"
                if self.routing.channel_context_enabled and self.config.channel_context_limit > 0
                else "关闭"
            )
            persona = self.persona_loader.get()
            split_str = (
                f"开启（阈值 {self.config.reply_split_threshold} 字 / 最多 {self.config.reply_max_bubbles} 条）"
                if self.config.reply_split_threshold > 0
                else "关闭"
            )
            react_pct = int(round(self.config.reaction_probability * 100))
            mem_sum_str = (
                f"每 {self.config.memory_summary_interval_rounds} 轮"
                if self.config.memory_summary_interval_rounds > 0
                else "关闭"
            )
            gp_status_str = self.group_profiles.format_status_line(
                pending_messages=self.self_fit.group_buffer.pending_count,
                message_threshold=self.config.group_profile_message_threshold,
            )
            aistudio_status_line = ""
            if self.routing.provider_models.get("aistudio"):
                aistudio_effective = self.routing.models_for_provider("aistudio")
                if len(self.routing.models) == 1:
                    aistudio_status_line = (
                        f"**AI Studio (pg) 模型顺序**：已固定单模型 `{aistudio_effective[0]}`\n"
                    )
                else:
                    aistudio_status_line = (
                        "**AI Studio (pg) 模型顺序**："
                        + " → ".join(f"`{m}`" for m in aistudio_effective)
                        + "\n"
                    )
            v_cd_str = (
                f"{self.config.vertex_429_cooldown_seconds:g}s"
                if self.config.vertex_429_cooldown_seconds > 0
                else "关闭"
            )
            hedge_str = (
                f"{self.config.aistudio_hedge_delay_seconds:g}s"
                if self.config.aistudio_hedge_delay_seconds > 0
                else "关闭"
            )
            status_text = (
                f"**模型顺序**\n{models_lines}\n\n"
                f"{aistudio_status_line}"
                f"**Key 策略**：{strategy_str}\n"
                f"**Key 池数量**：{pool_str}\n"
                f"**调度调优**：快速V 429 冷却 {v_cd_str}｜pg 对冲延迟 {hedge_str}｜超时 V {self.config.api_timeout_seconds:g}s / pg {self.config.aistudio_timeout_seconds:g}s\n"
                f"**人设与社区**：{persona.name} · {persona.community_name}\n"
                f"**记忆模式**：群内全服共享（跨频道共用上下文与共享记忆池，仅「{self.config.admin_role_name}」可清空）｜私信个人独立\n"
                f"**频道围观**：{ch_ctx_str}\n"
                f"**自拟合**：记忆总结 {mem_sum_str}｜群画像 {gp_status_str}\n"
                f"**回复节奏**：自然分段{split_str}｜表情反应 {react_pct}%\n"
                f"**冷却秒数**：{cooldown_str} 秒\n"
                f"**上下文上限**：{self.config.context_rounds} 轮\n"
                f"**全局并发上限**：{self.config.max_concurrent}"
            )
            await interaction.response.send_message(
                status_text,
                allowed_mentions=discord.AllowedMentions.none(),
            )

        @self.tree.command(
            name="记忆",
            description="查看长期记忆（群内为全群共享记忆，私信为个人记忆）",
        )
        async def memory_command(interaction: discord.Interaction) -> None:
            user_id = interaction.user.id
            guild_id = _resolve_interaction_guild_id(interaction)
            is_shared_guild = guild_id is not None
            scope_id = guild_memory_scope_id(guild_id) if is_shared_guild else user_id

            rule_items = self.liveliness.get_memories(scope_id)
            summary_items = self.liveliness.get_summary_memories(scope_id)
            total_count = len(rule_items) + len(summary_items)
            persona = self.persona_loader.get()
            if total_count == 0:
                if is_shared_guild:
                    text = (
                        f"我这边暂时还没记下全群共享记忆呢。\n"
                        f"群友平时在各频道找 {persona.name} 聊天时，顺口提一句「叫我XX」「我喜欢XX」「记住我…」就会自动记入共享池，"
                        f"全群聊满一定轮数后也会在后台自动整理总结；如需清空可由「{self.config.admin_role_name}」身份组使用 `/忘记`。"
                    )
                else:
                    text = (
                        f"我这边暂时还没记下关于你的私信个人记忆呢。\n"
                        f"私信找 {persona.name} 聊天时，顺口提一句「叫我XX」「我喜欢XX」「记住我…」就会自动记下，"
                        f"聊满一定轮数后也会在后台自动整理总结；随时可以用 `/忘记` 清除。"
                    )
            else:
                if is_shared_guild:
                    header = f"**{persona.name} 记住的全群共享记忆（共 {total_count} 条）**"
                    footer = (
                        f"\n如需删除，可由「{self.config.admin_role_name}」身份组成员使用 `/忘记`"
                        "（支持填关键词只删部分，留空则清空全部共享记忆）。"
                    )
                else:
                    header = f"**{persona.name} 记住的关于你的私信个人记忆（共 {total_count} 条）**"
                    footer = "\n如需删除，可使用 `/忘记`（支持填关键词只删部分，留空则清空全部含总结记忆）。"

                lines = [header]
                if rule_items:
                    grouped_rule: dict[str, list[str]] = {}
                    for item in rule_items:
                        label = CATEGORY_LABELS.get(item.category, item.category)
                        grouped_rule.setdefault(label, []).append(item.content)
                    lines.append("\n**【来源：规则提取】**")
                    for label, vals in grouped_rule.items():
                        lines.append(f"**{label}**")
                        for val in vals:
                            lines.append(f"- {val}")

                if summary_items:
                    grouped_sum: dict[str, list[str]] = {}
                    for item in summary_items:
                        label = SUMMARY_CATEGORY_LABELS.get(item.category, item.category)
                        grouped_sum.setdefault(label, []).append(item.content)
                    lines.append("\n**【来源：模型总结】**")
                    for label, vals in grouped_sum.items():
                        lines.append(f"**{label}**")
                        for val in vals:
                            lines.append(f"- {val}")

                lines.append(footer)
                text = "\n".join(lines)
                if len(text) > MAX_REPLY_LEN:
                    text = text[: MAX_REPLY_LEN - 1].rstrip() + "…"

            await interaction.response.send_message(
                text,
                ephemeral=True,
                allowed_mentions=discord.AllowedMentions.none(),
            )

        @self.tree.command(
            name="忘记",
            description="清除长期记忆（群内清共享记忆仅限管理员，私信可清个人记忆）",
        )
        @app_commands.describe(关键词="可选：只删除包含该关键词的记忆；留空则清空全部")
        async def forget_command(
            interaction: discord.Interaction,
            关键词: str | None = None,
        ) -> None:
            user_id = interaction.user.id
            channel_id = interaction.channel_id or 0
            guild_id = _resolve_interaction_guild_id(interaction)
            is_shared_guild = guild_id is not None

            if is_shared_guild and not has_admin_role(
                interaction.user, self.config.admin_role_name
            ):
                logger.warning(
                    "admin_denied user_id=%s channel_id=%s source=forget",
                    user_id,
                    channel_id,
                )
                await interaction.response.send_message(
                    f"权限不足：全群共享记忆仅限拥有「{self.config.admin_role_name}」身份组的成员清除。",
                    ephemeral=True,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return

            scope_id = guild_memory_scope_id(guild_id) if is_shared_guild else user_id
            kw = 关键词.strip() if isinstance(关键词, str) and 关键词.strip() else None
            removed = self.liveliness.clear_memories(scope_id, keyword=kw)
            if kw is None:
                self.self_fit.clear_user_buffer(scope_id)
            logger.info(
                "memory_cleared scope=%s user_id=%s guild_id=%s filtered=%s removed=%d",
                "guild" if is_shared_guild else "dm",
                user_id,
                guild_id or 0,
                bool(kw),
                removed,
            )
            target_label = "全群共享记忆" if is_shared_guild else "私信个人记忆"
            if kw:
                if removed:
                    msg = f"好嘞，已经把包含「{kw}」的 {removed} 条{target_label}忘掉啦。"
                else:
                    msg = f"没找到包含「{kw}」的{target_label}哦，可以用 `/记忆` 先看看都记了些啥。"
            else:
                if removed:
                    msg = f"好嘞，已经清空了全部 {removed} 条{target_label}。"
                else:
                    msg = f"这边本来就没有存下的{target_label}啦。"

            await interaction.response.send_message(
                msg,
                ephemeral=True,
                allowed_mentions=discord.AllowedMentions.none(),
            )

        @self.tree.command(name="好感度", description="查看你和我的当前好感度等级与今日涨幅")
        async def affection_command(interaction: discord.Interaction) -> None:
            user_id = interaction.user.id
            status = self.liveliness.get_affection_status(user_id)
            persona = self.persona_loader.get()
            if status.next_level_points is not None:
                progress_line = f"{status.points} / {status.next_level_points}（距下一级还差 {max(0, status.next_level_points - status.points)} 点）"
            else:
                progress_line = f"{status.points}（已满级）"

            text = (
                f"**与 {persona.name} 的熟络度**\n"
                f"- **当前等级**：Lv.{status.level} {status.level_name}\n"
                f"- **好感点数**：{progress_line}\n"
                f"- **今日聊天涨幅**：{status.daily_gain} / {status.daily_cap}\n"
                f"- **累计互动次数**：{status.total_chats} 次"
            )
            await interaction.response.send_message(
                text,
                ephemeral=True,
                allowed_mentions=discord.AllowedMentions.none(),
            )

        @self.tree.command(
            name="管理",
            description="【管理员专属】手动选择 Key、开关轮询与调整模型列表",
        )
        async def admin_command(interaction: discord.Interaction) -> None:
            if not has_admin_role(interaction.user, self.config.admin_role_name):
                logger.warning(
                    "admin_denied user_id=%s channel_id=%s source=command",
                    interaction.user.id,
                    interaction.channel_id or 0,
                )
                await interaction.response.send_message(
                    f"权限不足：仅拥有「{self.config.admin_role_name}」身份组的成员可以使用此命令。",
                    ephemeral=True,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
                return

            view = AdminControlView(self)
            await interaction.response.send_message(
                render_admin_panel_text(self),
                view=view,
                ephemeral=True,
                allowed_mentions=discord.AllowedMentions.none(),
            )

    async def setup_hook(self) -> None:
        self.http_session = aiohttp.ClientSession()
        self.vertex = VertexClient(
            key_pool=self.key_pool,
            routing=self.routing,
            system_prompt=self.config.system_prompt,
            max_concurrent=self.config.max_concurrent,
            timeout_seconds=self.config.api_timeout_seconds,
            aistudio_timeout_seconds=self.config.aistudio_timeout_seconds,
            aistudio_hedge_delay_seconds=self.config.aistudio_hedge_delay_seconds,
            vertex_429_cooldown_seconds=self.config.vertex_429_cooldown_seconds,
            session=self.http_session,
        )
        synced = await self.tree.sync()
        self.self_fit.start_periodic_loop(
            extra_messages_fetcher=self._fetch_guild_messages_for_group_profile
        )
        logger.info(
            "slash_commands_synced count=%d commands=%s",
            len(synced),
            ",".join(cmd.name for cmd in synced),
        )

    async def close(self) -> None:
        self.self_fit.close()
        self.contexts.close()
        self.liveliness.close()
        if self.http_session is not None and not self.http_session.closed:
            await self.http_session.close()
        await super().close()

    async def _fetch_guild_messages_for_group_profile(self) -> GroupSample | None:
        """Fallback fetcher used by the periodic timer when the live guild buffer is empty."""
        if self.user is None:
            return None
        allowlist = self.self_fit.group_profile_channel_allowlist
        temp_buf = GroupMessageBuffer()
        fetched_channels = 0
        for guild in getattr(self, "guilds", ()):
            for channel in getattr(guild, "text_channels", ()):
                cid = getattr(channel, "id", None)
                if cid is None:
                    continue
                if allowlist and int(cid) not in allowlist:
                    continue
                history_fn = getattr(channel, "history", None)
                if history_fn is None:
                    continue
                recent: list[Any] = []
                try:
                    async for item in history_fn(limit=30):
                        recent.append(item)
                except (discord.Forbidden, discord.HTTPException):
                    continue
                except Exception:
                    continue
                recent.reverse()
                ch_name = str(getattr(channel, "name", None) or f"ch-{cid}")
                added_any = False
                for item in recent:
                    author = getattr(item, "author", None)
                    author_id = getattr(author, "id", None)
                    if (
                        author is None
                        or author_id is None
                        or author_id == self.user.id
                        or bool(getattr(author, "bot", False))
                    ):
                        continue
                    content = getattr(item, "content", "") or ""
                    if isinstance(content, str) and not content.lstrip().startswith("/"):
                        if temp_buf.record(
                            channel_id=int(cid),
                            channel_name=ch_name,
                            author_id=int(author_id),
                            content=content,
                        ):
                            added_any = True
                if added_any:
                    fetched_channels += 1
                    if fetched_channels >= 5:
                        break
            if fetched_channels >= 5:
                break

        sample = temp_buf.build_sample()
        return sample if sample.message_count >= self.config.group_profile_min_messages else None

    async def _maybe_migrate_legacy_memories(
        self,
        *,
        guild_override: Any | None = None,
        allow_fetch_users: bool = True,
    ) -> None:
        """One-time migration of legacy per-user long-term memories into the guild shared pool."""
        if self.liveliness.has_migrated_legacy_memories():
            return
        legacy_uids = self.liveliness.get_legacy_memory_user_ids()
        if not legacy_uids:
            return

        target_guild = guild_override
        if target_guild is None:
            guilds = list(getattr(self, "guilds", ()) or ())
            if not guilds:
                return
            community = self.persona_loader.get().community_name
            for g in guilds:
                gname = str(getattr(g, "name", "") or "")
                if community and community in gname:
                    target_guild = g
                    break
            if target_guild is None and len(guilds) == 1:
                target_guild = guilds[0]
            if target_guild is None:
                return

        target_gid = getattr(target_guild, "id", None)
        if target_gid is None:
            return

        user_labels: dict[int, str] = {}
        get_member = getattr(target_guild, "get_member", None)
        for uid in legacy_uids:
            user_obj = None
            if callable(get_member):
                try:
                    user_obj = get_member(uid)
                except Exception:
                    user_obj = None
            if user_obj is None:
                try:
                    user_obj = self.get_user(uid)
                except Exception:
                    user_obj = None
            if user_obj is None and allow_fetch_users:
                try:
                    user_obj = await self.fetch_user(uid)
                except Exception:
                    user_obj = None
            if user_obj is not None:
                label = (
                    getattr(user_obj, "display_name", None)
                    or getattr(user_obj, "global_name", None)
                    or getattr(user_obj, "name", None)
                )
                if isinstance(label, str) and label.strip():
                    user_labels[uid] = label.strip()

        rule_copied, summary_copied = self.liveliness.migrate_legacy_user_memories_to_guild(
            int(target_gid),
            user_labels=user_labels,
        )
        logger.info(
            "legacy_memory_migrated guild_id=%s rule_copied=%d summary_copied=%d",
            int(target_gid),
            rule_copied,
            summary_copied,
        )

    async def on_ready(self) -> None:
        if self.user is None:
            return
        if not self._ready_logged:
            self._ready_logged = True
            await self._maybe_migrate_legacy_memories(allow_fetch_users=True)
            logger.info(
                "bot_started account=%s user_id=%s key_pool=%d/%d primary=%d/%d fallback=%d/%d rotation=%s selected_key=%s ch_ctx=%s/%d vertex_timeout=%gs aistudio_timeout=%gs aistudio_hedge_delay=%gs vertex_429_cooldown=%gs models=%s aistudio_models=%s",
                str(self.user),
                self.user.id,
                self.key_pool.active_count,
                self.key_pool.total_count,
                self.key_pool.primary_active_count,
                len(self.key_pool.primary_entries),
                self.key_pool.fallback_active_count,
                len(self.key_pool.fallback_entries),
                self.routing.rotation_enabled,
                self.routing.selected_project_id or "auto",
                self.routing.channel_context_enabled,
                self.config.channel_context_limit,
                self.config.api_timeout_seconds,
                self.config.aistudio_timeout_seconds,
                self.config.aistudio_hedge_delay_seconds,
                self.config.vertex_429_cooldown_seconds,
                " -> ".join(self.routing.models),
                " -> ".join(self.routing.models_for_provider("aistudio")),
            )

    async def _fetch_channel_context(self, message: discord.Message) -> str:
        """Fetch recent messages from the current guild channel for ambient awareness."""
        if self.user is None or message.guild is None:
            return ""
        limit = self.config.channel_context_limit
        if not self.routing.channel_context_enabled or limit <= 0:
            return ""
        allowlist = self.config.channel_context_allowlist
        if allowlist and message.channel.id not in allowlist:
            return ""
        history_fn = getattr(message.channel, "history", None)
        if history_fn is None:
            return ""

        recent: list[Any] = []
        try:
            async for item in history_fn(limit=limit, before=message):
                recent.append(item)
        except (discord.Forbidden, discord.HTTPException) as exc:
            logger.warning(
                "channel_context_fetch_failed channel_id=%s status=%s",
                message.channel.id,
                getattr(exc, "status", "unknown"),
            )
            return ""
        except Exception as exc:
            logger.warning(
                "channel_context_fetch_error channel_id=%s err=%s",
                message.channel.id,
                type(exc).__name__,
            )
            return ""

        if not recent:
            return ""
        recent.reverse()  # chronological order (oldest -> newest)
        return format_channel_context(
            recent,
            bot_id=self.user.id,
            max_total_chars=self.config.channel_context_max_chars,
        )

    async def _is_reply_to_bot(self, message: discord.Message) -> bool:
        if self.user is None or message.reference is None:
            return False

        ref = message.reference
        ref_type = getattr(ref, "type", None)
        if ref_type is not None and ref_type != discord.MessageReferenceType.reply:
            return False

        resolved = ref.resolved
        if isinstance(resolved, discord.DeletedReferencedMessage):
            return False
        if isinstance(resolved, discord.Message):
            return resolved.author.id == self.user.id

        cached = ref.cached_message
        if cached is not None:
            return cached.author.id == self.user.id

        if ref.message_id is not None:
            try:
                ref_msg = await message.channel.fetch_message(ref.message_id)
                return ref_msg.author.id == self.user.id
            except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                return False

        return False

    async def _maybe_add_reaction(
        self, message: discord.Message, cleaned_text: str
    ) -> str | None:
        """Occasionally react to the user's message with a contextual emoji."""
        prob = self.config.reaction_probability
        if prob <= 0.0 or not cleaned_text:
            return None
        add_reaction = getattr(message, "add_reaction", None)
        if add_reaction is None:
            return None
        if self._rng.random() >= prob:
            return None

        emoji = pick_reaction_emoji(
            cleaned_text,
            emoji_map=self.persona_loader.get().reaction_emojis,
            rng=self._rng,
        )
        try:
            await add_reaction(emoji)
            return emoji
        except Exception as exc:
            logger.debug(
                "reaction_add_skipped channel_id=%s err=%s",
                message.channel.id,
                type(exc).__name__,
            )
            return None

    async def _safe_reply_chunks(self, message: discord.Message, text: str) -> None:
        chunks = split_message(text, MAX_REPLY_LEN)
        if not chunks:
            return
        await self._send_bubbles(message, chunks, paced=False, remaining_delay=0.0)

    def _prepare_reply_bubbles(
        self,
        text: str,
        *,
        notice: str | None = None,
    ) -> list[str]:
        bubbles = split_natural_bubbles(
            text,
            split_threshold=self.config.reply_split_threshold,
            max_bubbles=self.config.reply_max_bubbles,
            max_len=MAX_REPLY_LEN,
        )
        if not bubbles:
            return []
        if notice:
            first_with_notice = f"（提示：{notice}）\n\n{bubbles[0]}"
            if len(first_with_notice) <= MAX_REPLY_LEN:
                bubbles[0] = first_with_notice
            else:
                bubbles = split_message(first_with_notice, MAX_REPLY_LEN) + bubbles[1:]
        return bubbles

    async def _send_bubbles(
        self,
        message: discord.Message,
        bubbles: list[str],
        *,
        paced: bool,
        remaining_delay: float,
    ) -> None:
        if not bubbles:
            return
        reply_mentions = CHAT_ALLOWED_MENTIONS
        try:
            await message.reply(bubbles[0], allowed_mentions=reply_mentions)
        except discord.HTTPException:
            # Fallback if original message was deleted while generating.
            try:
                await message.channel.send(bubbles[0], allowed_mentions=reply_mentions)
            except discord.HTTPException as exc:
                logger.warning(
                    "discord_send_failed user_id=%s channel_id=%s status=%s",
                    message.author.id,
                    message.channel.id,
                    getattr(exc, "status", "unknown"),
                )
                return

        per_bubble_cap = float(self.config.reply_delay_max_seconds)
        budget = max(0.0, float(remaining_delay))
        for chunk in bubbles[1:]:
            if paced and budget > 0.0 and per_bubble_cap > 0.0:
                delay = min(
                    budget,
                    compute_typing_delay(chunk, max_seconds=per_bubble_cap),
                )
                if delay > 0.0:
                    budget -= delay
                    async with message.channel.typing():
                        await self._sleep(delay)
            try:
                await message.channel.send(chunk, allowed_mentions=reply_mentions)
            except discord.HTTPException as exc:
                logger.warning(
                    "discord_send_failed user_id=%s channel_id=%s status=%s",
                    message.author.id,
                    message.channel.id,
                    getattr(exc, "status", "unknown"),
                )
                break

    async def _download_images(
        self,
        accepted: list[tuple[Any, str]],
        *,
        user_id: int,
        channel_id: int,
    ) -> tuple[list[dict[str, Any]], str | None]:
        parts: list[dict[str, Any]] = []
        for att, mime in accepted:
            try:
                raw = await att.read()
            except (discord.HTTPException, OSError) as exc:
                logger.warning(
                    "attachment_download_failed user_id=%s channel_id=%s err=%s",
                    user_id,
                    channel_id,
                    type(exc).__name__,
                )
                return [], "图片附件下载失败，本次仅按文本处理。"

            if len(raw) > MAX_IMAGE_BYTES:
                return [], "图片实际大小超过 8MB 上限，本次仅按文本处理。"

            parts.append(build_inline_data_part(mime, raw))
        return parts, None

    async def on_message(self, message: discord.Message) -> None:
        if self.user is None or self.vertex is None:
            return
        if message.author.bot or message.author.id == self.user.id:
            return

        is_dm = message.guild is None
        if not is_dm:
            if self.self_fit.record_guild_message(message, bot_id=self.user.id):
                self.self_fit.maybe_schedule_group_summary()
        mentioned_user_ids = [u.id for u in message.mentions]

        is_reply_to_bot = False
        if not is_dm and self.user.id not in mentioned_user_ids and message.reference is not None:
            is_reply_to_bot = await self._is_reply_to_bot(message)

        if not should_trigger(
            author_id=message.author.id,
            author_is_bot=message.author.bot,
            bot_id=self.user.id,
            is_dm=is_dm,
            mentioned_user_ids=mentioned_user_ids,
            mention_everyone=message.mention_everyone,
            is_reply_to_bot=is_reply_to_bot,
        ):
            return

        cleaned_text = strip_bot_mention(message.content or "", self.user.id)
        att_result = filter_image_attachments(message.attachments)

        if not cleaned_text and not att_result.accepted:
            if att_result.notice:
                reply_msg = f"{att_result.notice}（当前消息没有可处理的文本内容，请附带文字后重试。）"
            else:
                reply_msg = USAGE_HINT
            await self._safe_reply_chunks(message, reply_msg)
            return

        wait_remaining = self.cooldowns.check_and_consume(message.author.id)
        if wait_remaining > 0:
            wait_sec = max(1, math.ceil(wait_remaining))
            await self._safe_reply_chunks(message, f"请稍等 {wait_sec} 秒后再试。")
            return

        channel_id = message.channel.id
        user_id = message.author.id
        guild_id = (
            int(message.guild.id)
            if (not is_dm and getattr(message.guild, "id", None) is not None)
            else None
        )
        is_shared_guild = guild_id is not None
        memory_scope_id = guild_memory_scope_id(guild_id) if is_shared_guild else user_id
        notice = att_result.notice

        if is_shared_guild and not self.liveliness.has_migrated_legacy_memories():
            await self._maybe_migrate_legacy_memories(
                guild_override=message.guild,
                allow_fetch_users=False,
            )

        await self._maybe_add_reaction(message, cleaned_text)

        bubbles_to_send: list[str] = []
        remaining_delay_budget = float(self.config.reply_total_delay_max_seconds)
        error_reply: str | None = None

        async with message.channel.typing():
            image_parts: list[dict[str, Any]] = []
            if att_result.accepted:
                image_parts, dl_notice = await self._download_images(
                    att_result.accepted,
                    user_id=user_id,
                    channel_id=channel_id,
                )
                if dl_notice is not None:
                    notice = dl_notice
                    image_parts = []

            if not cleaned_text and not image_parts:
                error_reply = notice or USAGE_HINT
            else:
                ambient_context = await self._fetch_channel_context(message)
                speaker_name = (
                    getattr(message.author, "display_name", None)
                    or getattr(message.author, "global_name", None)
                    or getattr(message.author, "name", None)
                    or "群友"
                )
                speaker_tag = sanitize_speaker_tag(speaker_name)
                channel_name = getattr(message.channel, "name", None)

                user_parts: list[dict[str, Any]] = []
                prompt_text = cleaned_text if cleaned_text else "请查看图片内容并回复。"
                if is_shared_guild:
                    other_mentions = [
                        f"{getattr(u, 'display_name', None) or getattr(u, 'name', '群友')} (id:{u.id})"
                        for u in message.mentions
                        if u.id != self.user.id
                    ]
                    mention_note = (
                        f"，消息中提到了：{'、'.join(other_mentions)}"
                        if other_mentions
                        else ""
                    )
                    loc_note = f" 在 #{channel_name}" if channel_name else ""
                    speaker_header = (
                        f"[当前发言者：{speaker_name} (id:{user_id}){loc_note}{mention_note}]"
                    )
                    if ambient_context:
                        full_prompt_text = (
                            f"{ambient_context}\n\n"
                            f"{speaker_header}\n"
                            f"{prompt_text}"
                        )
                    else:
                        full_prompt_text = f"{speaker_header}\n{prompt_text}"
                else:
                    full_prompt_text = prompt_text
                user_parts.append({"text": full_prompt_text})
                user_parts.extend(image_parts)

                now = self._now_fn() if self._now_fn is not None else None
                raw_pending_memories = (
                    extract_memory_candidates(cleaned_text) if cleaned_text else []
                )
                if is_shared_guild:
                    pending_memories = [
                        (cat, attribute_memory_for_shared_pool(cat, val, speaker_name))
                        for cat, val in raw_pending_memories
                    ]
                else:
                    pending_memories = raw_pending_memories

                affection_status = self.liveliness.get_affection_status(
                    user_id, now=now
                )
                memory_summary = self.liveliness.format_memories_for_prompt(
                    memory_scope_id, extra_candidates=pending_memories
                )
                shared_topics = self.liveliness.get_shared_topics(memory_scope_id)
                group_profile_text = self.group_profiles.format_for_prompt()
                persona = self.persona_loader.get()
                bot_display_name = (
                    getattr(self.user, "display_name", None)
                    or getattr(self.user, "name", None)
                )
                dynamic_system_prompt = build_system_prompt(
                    persona,
                    now=now,
                    user_display_name=speaker_name,
                    memory_summary=memory_summary,
                    memory_is_shared=is_shared_guild,
                    affection_status=affection_status,
                    shared_topics=shared_topics,
                    group_profile=group_profile_text,
                    group_profile_max_chars=self.config.group_profile_max_chars,
                    extra_system_prompt=(
                        self.config.system_prompt
                        if self.config.system_prompt_is_custom
                        else None
                    ),
                    bot_display_name=bot_display_name,
                    is_dm=is_dm,
                )

                session_key = (channel_id, user_id)
                lock = self._session_locks.setdefault(session_key, asyncio.Lock())

                async with lock:
                    if is_shared_guild:
                        assert guild_id is not None
                        history = self.contexts.get_guild_history(guild_id)
                    else:
                        history = self.contexts.get_history(channel_id, user_id)
                    contents = history + [{"role": "user", "parts": user_parts}]

                    try:
                        result = await self.vertex.generate(
                            contents=contents,
                            user_id=user_id,
                            channel_id=channel_id,
                            system_prompt=dynamic_system_prompt,
                        )
                    except VertexAllFailedError as exc:
                        error_reply = exc.user_message
                    else:
                        if cleaned_text and image_parts:
                            history_user_text = (
                                f"{cleaned_text}\n[附带 {len(image_parts)} 张图片]"
                            )
                        elif cleaned_text:
                            history_user_text = cleaned_text
                        else:
                            history_user_text = f"[发送了 {len(image_parts)} 张图片]"

                        if is_shared_guild:
                            assert guild_id is not None
                            stored_user_text = _format_shared_history_user_text(
                                speaker_name, user_id, channel_name, history_user_text
                            )
                            self.contexts.append_guild_round(
                                guild_id, stored_user_text, result.text
                            )
                            for cat, val in pending_memories:
                                self.liveliness.add_memory(
                                    memory_scope_id,
                                    cat,
                                    val,
                                    speaker_tag=speaker_tag,
                                )
                            aff_result = self.liveliness.record_chat_interaction(
                                user_id, now=now
                            )
                            scope_total_chats = self.liveliness.increment_scope_chats(
                                memory_scope_id
                            )
                            self.self_fit.record_chat_round(
                                user_id=memory_scope_id,
                                channel_id=channel_id,
                                user_text=stored_user_text,
                                bot_text=result.text,
                                total_chats=scope_total_chats,
                            )
                        else:
                            self.contexts.append_round(
                                channel_id, user_id, history_user_text, result.text
                            )
                            for cat, val in pending_memories:
                                self.liveliness.add_memory(user_id, cat, val)
                            aff_result = self.liveliness.record_chat_interaction(
                                user_id, now=now
                            )
                            self.self_fit.record_chat_round(
                                user_id=user_id,
                                channel_id=channel_id,
                                user_text=history_user_text,
                                bot_text=result.text,
                                total_chats=aff_result.status.total_chats,
                            )

                        bubbles_to_send = self._prepare_reply_bubbles(
                            result.text, notice=notice
                        )
                        if (
                            bubbles_to_send
                            and remaining_delay_budget > 0.0
                            and self.config.reply_delay_max_seconds > 0.0
                        ):
                            target_d0 = compute_typing_delay(
                                bubbles_to_send[0],
                                max_seconds=self.config.reply_delay_max_seconds,
                            )
                            elapsed_s = max(0.0, result.elapsed_ms / 1000.0)
                            d0 = min(
                                remaining_delay_budget,
                                max(0.0, target_d0 - elapsed_s),
                            )
                            if d0 > 0.0:
                                remaining_delay_budget -= d0
                                await self._sleep(d0)

        if error_reply is not None:
            await self._safe_reply_chunks(message, error_reply)
            return

        if bubbles_to_send:
            await self._send_bubbles(
                message,
                bubbles_to_send,
                paced=True,
                remaining_delay=remaining_delay_budget,
            )


def main() -> None:
    configure_logging()

    try:
        config = Config.from_env(require_token=True)
    except ValueError as exc:
        logger.error("config_error detail=%s", exc)
        sys.exit(1)

    try:
        key_pool = KeyPool.load_from_dir(config.keys_dir)
    except KeyPoolError as exc:
        logger.error("key_pool_startup_error detail=%s", exc)
        sys.exit(1)

    bot = ChatBot(
        config=config,
        key_pool=key_pool,
        runtime_settings_path=config.runtime_settings_path,
        contexts_db_path=config.contexts_db_path,
        liveliness_db_path=config.liveliness_db_path,
        group_profile_path=config.group_profile_path,
        persona_path=config.persona_path,
    )
    bot.run(config.discord_token, log_handler=None)


if __name__ == "__main__":
    main()
