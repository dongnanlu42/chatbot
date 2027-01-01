"""Vertex AI Express Mode / AI Studio REST client with rotation, 429 cooldown, and hedged racing."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Sequence

import aiohttp

from config import (
    DEFAULT_AISTUDIO_HEDGE_DELAY_SECONDS,
    DEFAULT_AISTUDIO_TIMEOUT_SECONDS,
    DEFAULT_API_TIMEOUT_SECONDS,
    DEFAULT_VERTEX_429_COOLDOWN_SECONDS,
)
from keys import KeyEntry, KeyPool
from state import (
    PROVIDER_MODEL_ALIASES,
    RuntimeRoutingStore,
    normalize_provider_models,
    select_models_for_provider,
)

logger = logging.getLogger("chatbot.vertex")

ENDPOINT_TEMPLATE = (
    "https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent"
)

# Transport signature: (url, headers, payload, timeout_seconds) -> (http_status, json_body_or_none)
HttpPostFn = Callable[
    [str, dict[str, str], dict[str, Any], float],
    Awaitable[tuple[int, dict[str, Any] | None]],
]


def _canonical_provider(provider: str) -> str:
    cleaned = (provider or "").strip().lower()
    return PROVIDER_MODEL_ALIASES.get(cleaned, cleaned)


def _is_vertex_provider(provider: str) -> bool:
    return _canonical_provider(provider) == "vertex"


def _is_aistudio_provider(provider: str) -> bool:
    return _canonical_provider(provider) == "aistudio"


@dataclass(frozen=True)
class GenerateResult:
    text: str
    model: str
    project_id: str
    status: int
    elapsed_ms: int


@dataclass(frozen=True)
class _InFlightAttempt:
    launch_index: int
    model: str
    started_mono: float


class VertexAllFailedError(RuntimeError):
    """Raised when every available model/key attempt fails."""

    def __init__(self, user_message: str, *, reason: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.reason = reason


def build_payload(
    contents: list[dict[str, Any]],
    system_prompt: str = "",
) -> dict[str, Any]:
    """Build Vertex AI generateContent payload without thinkingBudget/thinkingConfig."""
    payload: dict[str, Any] = {"contents": contents}
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    return payload


def extract_reply_text(body: dict[str, Any] | None) -> tuple[str | None, str | None]:
    """Extract assistant reply text from a Vertex AI generateContent response."""
    if not isinstance(body, dict):
        return None, "empty"

    candidates = body.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = body.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            return None, "blocked"
        return None, "empty"

    first = candidates[0]
    if not isinstance(first, dict):
        return None, "empty"

    content = first.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    texts: list[str] = []
    if isinstance(parts, list):
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("thought") is True:
                continue
            text = part.get("text")
            if isinstance(text, str) and text:
                texts.append(text)

    combined = "".join(texts).strip()
    if combined:
        return combined, None

    finish_reason = str(first.get("finishReason") or "").upper()
    if finish_reason in {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}:
        return None, "blocked"

    return None, "empty"


class VertexClient:
    """Calls Vertex AI / AI Studio with rotation, Vertex 429 cooldown, and AI Studio hedged racing."""

    def __init__(
        self,
        *,
        key_pool: KeyPool,
        models: Sequence[str] | None = None,
        routing: RuntimeRoutingStore | None = None,
        provider_models: Mapping[str, Sequence[str]] | None = None,
        system_prompt: str,
        max_concurrent: int = 3,
        timeout_seconds: float = DEFAULT_API_TIMEOUT_SECONDS,
        aistudio_timeout_seconds: float = DEFAULT_AISTUDIO_TIMEOUT_SECONDS,
        aistudio_hedge_delay_seconds: float = DEFAULT_AISTUDIO_HEDGE_DELAY_SECONDS,
        vertex_429_cooldown_seconds: float = DEFAULT_VERTEX_429_COOLDOWN_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        session: aiohttp.ClientSession | None = None,
        post_fn: HttpPostFn | None = None,
    ) -> None:
        resolved_models = tuple(models) if models is not None else (
            routing.models if routing is not None else ()
        )
        if not resolved_models:
            raise ValueError("models 不能为空")
        if max_concurrent < 1:
            raise ValueError("max_concurrent 必须大于等于 1")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds 必须大于 0")
        if aistudio_timeout_seconds <= 0:
            raise ValueError("aistudio_timeout_seconds 必须大于 0")
        if aistudio_hedge_delay_seconds < 0:
            raise ValueError("aistudio_hedge_delay_seconds 不能为负数")
        if vertex_429_cooldown_seconds < 0:
            raise ValueError("vertex_429_cooldown_seconds 不能为负数")
        if session is None and post_fn is None:
            raise ValueError("必须提供 session 或 post_fn")

        self.key_pool = key_pool
        self.routing = routing
        self._static_models = resolved_models
        self._provider_models: dict[str, tuple[str, ...]] = normalize_provider_models(
            provider_models
        )
        self.system_prompt = system_prompt
        self.max_concurrent = max_concurrent
        self.timeout_seconds = float(timeout_seconds)
        self.aistudio_timeout_seconds = float(aistudio_timeout_seconds)
        self.aistudio_hedge_delay_seconds = float(aistudio_hedge_delay_seconds)
        self.vertex_429_cooldown_seconds = float(vertex_429_cooldown_seconds)
        self._clock = clock
        self._session = session
        self._post_fn = post_fn or self._default_post
        self._semaphore = asyncio.Semaphore(max_concurrent)
        # (project_id, model) -> cooldown deadline timestamp from self._clock()
        self._vertex_429_cooldowns: dict[tuple[str, str], float] = {}

    @property
    def models(self) -> tuple[str, ...]:
        if self.routing is not None:
            return self.routing.models
        return self._static_models

    def models_for_provider(self, provider: str) -> tuple[str, ...]:
        """Return ordered models for the given key provider (respects single-model pinning)."""
        if self.routing is not None and not self._provider_models:
            return self.routing.models_for_provider(provider)
        effective_map = (
            dict(self.routing.provider_models) if self.routing is not None else {}
        )
        effective_map.update(self._provider_models)
        return select_models_for_provider(self.models, provider, effective_map)

    def timeout_for_provider(self, provider: str) -> float:
        """Return per-request HTTP timeout for the given key provider."""
        if _is_aistudio_provider(provider):
            return self.aistudio_timeout_seconds
        return self.timeout_seconds

    def _vertex_cooldown_remaining_at(
        self, project_id: str, model: str, now: float
    ) -> float:
        if self.vertex_429_cooldown_seconds <= 0.0:
            return 0.0
        key = (project_id, model)
        deadline = self._vertex_429_cooldowns.get(key)
        if deadline is None:
            return 0.0
        remaining = deadline - now
        if remaining <= 0.0:
            self._vertex_429_cooldowns.pop(key, None)
            return 0.0
        return remaining

    def vertex_cooldown_remaining(self, project_id: str, model: str) -> float:
        """Return remaining 429 cooldown seconds for a Vertex (project_id, model) pair."""
        return self._vertex_cooldown_remaining_at(project_id, model, self._clock())

    def active_vertex_cooldown_count(self) -> int:
        """Prune expired entries and return count of currently cooling Vertex (key, model) pairs."""
        if not self._vertex_429_cooldowns:
            return 0
        if self.vertex_429_cooldown_seconds <= 0.0:
            self._vertex_429_cooldowns.clear()
            return 0
        now = self._clock()
        expired = [k for k, deadline in self._vertex_429_cooldowns.items() if deadline <= now]
        for k in expired:
            self._vertex_429_cooldowns.pop(k, None)
        return len(self._vertex_429_cooldowns)

    def clear_vertex_cooldowns(self) -> int:
        """Clear all recorded Vertex 429 cooldown entries and return how many were cleared."""
        count = len(self._vertex_429_cooldowns)
        self._vertex_429_cooldowns.clear()
        return count

    def _mark_vertex_429_cooldown(self, project_id: str, model: str) -> float:
        if self.vertex_429_cooldown_seconds <= 0.0:
            return 0.0
        self._vertex_429_cooldowns[(project_id, model)] = (
            self._clock() + self.vertex_429_cooldown_seconds
        )
        return self.vertex_429_cooldown_seconds

    def _clear_vertex_429_cooldown(self, project_id: str, model: str) -> None:
        self._vertex_429_cooldowns.pop((project_id, model), None)

    @property
    def selected_project_id(self) -> str | None:
        if self.routing is not None:
            return self.routing.selected_project_id
        return None

    @property
    def rotation_enabled(self) -> bool:
        if self.routing is not None:
            return self.routing.rotation_enabled
        return True

    async def _default_post(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> tuple[int, dict[str, Any] | None]:
        assert self._session is not None
        timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        async with self._session.post(
            url,
            headers=headers,
            json=payload,
            timeout=timeout,
        ) as resp:
            status = resp.status
            body: dict[str, Any] | None = None
            if status == 200:
                try:
                    data = await resp.json(content_type=None)
                    if isinstance(data, dict):
                        body = data
                except (ValueError, aiohttp.ContentTypeError):
                    body = None
            else:
                # Drain response safely without logging body content.
                await resp.read()
            return status, body

    async def generate(
        self,
        *,
        contents: list[dict[str, Any]],
        user_id: int,
        channel_id: int,
        system_prompt: str | None = None,
    ) -> GenerateResult:
        """Generate a reply under the global concurrency limit."""
        if self._semaphore.locked():
            logger.info(
                "concurrency_queued user_id=%s channel_id=%s limit=%d",
                user_id,
                channel_id,
                self.max_concurrent,
            )

        async with self._semaphore:
            return await self._generate_with_rotation(
                contents=contents,
                user_id=user_id,
                channel_id=channel_id,
                system_prompt=(
                    self.system_prompt if system_prompt is None else system_prompt
                ),
            )

    async def _generate_with_rotation(
        self,
        *,
        contents: list[dict[str, Any]],
        user_id: int,
        channel_id: int,
        system_prompt: str,
    ) -> GenerateResult:
        selected_pid = self.selected_project_id
        rotation_enabled = self.rotation_enabled

        candidate_keys = self.key_pool.next_candidates(
            selected_project_id=selected_pid,
            rotation_enabled=rotation_enabled,
        )
        active_candidate_keys = [k for k in candidate_keys if not k.disabled]
        if not active_candidate_keys:
            logger.error(
                "vertex_no_active_keys user_id=%s channel_id=%s selected_project_id=%s rotation=%s",
                user_id,
                channel_id,
                selected_pid or "auto",
                rotation_enabled,
            )
            if selected_pid is not None and not rotation_enabled:
                raise VertexAllFailedError(
                    "当前指定的 API 线路不可用且已关闭轮询，请在 `/管理` 中切换 Key、恢复失效 Key 或开启轮询。",
                    reason="no_active_keys",
                )
            raise VertexAllFailedError(
                "当前服务暂时不可用（没有可用的 API 线路），请稍后再试或联系管理员检查。",
                reason="no_active_keys",
            )

        payload = build_payload(contents, system_prompt)
        bad_request_pairs: set[tuple[str, str]] = set()
        saw_retryable = False
        saw_cooldown_skip = False
        saw_auth_error = False
        saw_forbidden = False
        saw_bad_request = False
        saw_blocked = False

        # Pre-check whether any non-cooling attempt exists across all candidate keys.
        # Pinned single-model semantics:
        # - Fixed single model respects Vertex 429 cooldown and fast-fails over to fallback
        #   (e.g. pg/aistudio) or another non-cooling Vertex key whenever available.
        # - If NO non-cooling candidate/fallback exists at all while a single model is pinned,
        #   allow exactly 1 real probe attempt on the first active Vertex candidate.
        initial_now = self._clock()
        has_non_cooling_attempt = False
        first_cooling_vertex_target: tuple[str, str] | None = None
        for key_entry in active_candidate_keys:
            active_models = self.models_for_provider(key_entry.provider)
            if not active_models:
                continue
            if (
                not _is_vertex_provider(key_entry.provider)
                or self.vertex_429_cooldown_seconds <= 0.0
            ):
                has_non_cooling_attempt = True
                break
            for model in active_models:
                if (
                    self._vertex_cooldown_remaining_at(
                        key_entry.project_id, model, initial_now
                    )
                    <= 0.0
                ):
                    has_non_cooling_attempt = True
                    break
                if first_cooling_vertex_target is None:
                    first_cooling_vertex_target = (key_entry.project_id, model)
            if has_non_cooling_attempt:
                break

        single_model_probe_target: tuple[str, str] | None = None
        if (
            not has_non_cooling_attempt
            and len(self.models) == 1
            and first_cooling_vertex_target is not None
        ):
            single_model_probe_target = first_cooling_vertex_target

        cooldown_skipped_combos = 0
        cooldown_skipped_keys: set[str] = set()
        cooldown_min_remaining: float | None = None
        vertex_attempted = 0
        cooldown_log_emitted = False

        def emit_cooldown_skip_summary(next_provider: str) -> None:
            nonlocal cooldown_log_emitted
            if cooldown_skipped_combos <= 0 or cooldown_log_emitted:
                return
            cooldown_log_emitted = True
            min_rem_s = (
                max(1, int(math.ceil(cooldown_min_remaining)))
                if cooldown_min_remaining is not None and cooldown_min_remaining > 0.0
                else 0
            )
            logger.info(
                "vertex_cooldown_skip user_id=%s channel_id=%s skipped=%d keys=%d min_remaining_s=%d all_vertex_cooling=%s next_provider=%s reason=cooldown",
                user_id,
                channel_id,
                cooldown_skipped_combos,
                len(cooldown_skipped_keys),
                min_rem_s,
                "true" if vertex_attempted == 0 else "false",
                next_provider,
            )

        for key_entry in active_candidate_keys:
            if key_entry.disabled:
                continue

            active_models = self.models_for_provider(key_entry.provider)
            eligible_models = [
                m
                for m in active_models
                if (key_entry.provider, m) not in bad_request_pairs
            ]
            if not eligible_models:
                continue

            if _is_aistudio_provider(key_entry.provider):
                emit_cooldown_skip_summary(key_entry.provider)
                as_outcome = await self._attempt_aistudio_key(
                    key_entry=key_entry,
                    eligible_models=eligible_models,
                    payload=payload,
                    user_id=user_id,
                    channel_id=channel_id,
                )
                if as_outcome["result"] is not None:
                    return as_outcome["result"]
                for bad_model in as_outcome["bad_request_models"]:
                    bad_request_pairs.add((key_entry.provider, bad_model))
                if as_outcome["auth_invalid"]:
                    self.key_pool.mark_invalid(key_entry)
                    saw_auth_error = True
                if as_outcome["forbidden"]:
                    saw_forbidden = True
                if as_outcome["bad_request"]:
                    saw_bad_request = True
                if as_outcome["blocked"]:
                    saw_blocked = True
                if as_outcome["retryable"]:
                    saw_retryable = True
                continue

            is_vertex = _is_vertex_provider(key_entry.provider)
            if not is_vertex:
                emit_cooldown_skip_summary(key_entry.provider)

            call_timeout = self.timeout_for_provider(key_entry.provider)
            for model in eligible_models:
                if (key_entry.provider, model) in bad_request_pairs:
                    continue

                if is_vertex and self.vertex_429_cooldown_seconds > 0.0:
                    remaining = self._vertex_cooldown_remaining_at(
                        key_entry.project_id, model, self._clock()
                    )
                    if remaining > 0.0:
                        if single_model_probe_target == (key_entry.project_id, model):
                            logger.info(
                                "vertex_cooldown_probe user_id=%s channel_id=%s provider=%s model=%s project_id=%s remaining_s=%d reason=single_model_no_fallback",
                                user_id,
                                channel_id,
                                key_entry.provider,
                                model,
                                key_entry.project_id,
                                max(1, int(math.ceil(remaining))),
                            )
                        else:
                            cooldown_skipped_combos += 1
                            cooldown_skipped_keys.add(key_entry.project_id)
                            if (
                                cooldown_min_remaining is None
                                or remaining < cooldown_min_remaining
                            ):
                                cooldown_min_remaining = remaining
                            saw_cooldown_skip = True
                            continue

                if is_vertex:
                    vertex_attempted += 1

                outcome = await self._attempt_single(
                    key_entry=key_entry,
                    model=model,
                    payload=payload,
                    user_id=user_id,
                    channel_id=channel_id,
                    timeout_seconds=call_timeout,
                )

                kind = outcome["kind"]
                if kind == "ok":
                    if is_vertex:
                        self._clear_vertex_429_cooldown(key_entry.project_id, model)
                    emit_cooldown_skip_summary(key_entry.provider)
                    return outcome["result"]
                if kind == "auth_invalid":
                    # Only HTTP 401 unambiguously indicates invalid credentials:
                    # blacklist this key and skip its remaining models.
                    self.key_pool.mark_invalid(key_entry)
                    saw_auth_error = True
                    break  # Skip remaining models for this invalid key.
                if kind == "forbidden":
                    # HTTP 403 is treated as model/permission unavailability:
                    # skip current model without blacklisting the key and keep rotating.
                    saw_forbidden = True
                    continue
                if kind == "bad_request":
                    bad_request_pairs.add((key_entry.provider, model))
                    saw_bad_request = True
                    continue
                if kind == "blocked":
                    saw_blocked = True
                    continue
                # rate_limited (429) or retryable (5xx, timeout, network error, empty 200)
                saw_retryable = True

        emit_cooldown_skip_summary("none")

        if saw_retryable:
            if not rotation_enabled:
                raise VertexAllFailedError(
                    "当前模型服务限流或繁忙，所选线路暂时失败（已关闭 Key 轮询），请稍后再试。",
                    reason="rate_limit_or_busy",
                )
            raise VertexAllFailedError(
                "当前模型服务限流或繁忙，所有可用线路均暂时失败，请稍后再试。",
                reason="rate_limit_or_busy",
            )
        if saw_blocked and not saw_auth_error:
            raise VertexAllFailedError(
                "模型未能生成回复（可能触发了内容安全策略），请换个说法重试。",
                reason="blocked",
            )
        if saw_bad_request and not saw_auth_error:
            raise VertexAllFailedError(
                "请求参数或附件格式未被模型接受，请调整消息内容后重试。",
                reason="bad_request",
            )
        if saw_forbidden and not saw_auth_error:
            if not rotation_enabled:
                raise VertexAllFailedError(
                    "当前模型暂无权限或不可用（403），所选线路暂时失败（已关闭 Key 轮询），请切换模型/线路或稍后再试。",
                    reason="forbidden",
                )
            raise VertexAllFailedError(
                "当前可用模型均暂无权限或不可用（403），请稍后再试或联系管理员检查模型配置。",
                reason="forbidden",
            )
        if saw_cooldown_skip and not saw_auth_error:
            if not rotation_enabled:
                raise VertexAllFailedError(
                    "当前模型服务限流或繁忙，所选线路暂时失败（已关闭 Key 轮询），请稍后再试。",
                    reason="rate_limit_or_busy",
                )
            raise VertexAllFailedError(
                "当前模型服务限流或繁忙，所有可用线路均暂时失败，请稍后再试。",
                reason="rate_limit_or_busy",
            )
        if saw_auth_error:
            raise VertexAllFailedError(
                "当前服务鉴权异常，所有可用线路均已跳过，请稍后再试或联系管理员检查。",
                reason="auth_error",
            )
        raise VertexAllFailedError(
            "当前模型服务繁忙，暂时无法回复，请稍后再试。",
            reason="rate_limit_or_busy",
        )

    async def _attempt_aistudio_key(
        self,
        *,
        key_entry: KeyEntry,
        eligible_models: list[str],
        payload: dict[str, Any],
        user_id: int,
        channel_id: int,
    ) -> dict[str, Any]:
        """Execute models on an AI Studio (pg) key with hedged racing and true cancellation.

        Semantics:
        - Models are launched strictly in configured order (default 4n -> 4h).
        - If the first model succeeds within aistudio_hedge_delay_seconds, the second model
          is never called (preserving quota).
        - If the first model fails fast (429/403/5xx/400/blocked/network/timeout), the next
          model is launched immediately without waiting for the hedge delay.
        - If the first model is still running when aistudio_hedge_delay_seconds (> 0) elapses
          and a next model remains, the next model is launched concurrently (capped at 2
          in-flight requests). Whichever succeeds first wins, and the slower request is
          cancelled via Task.cancel() (closing the underlying aiohttp request).
        - HTTP 401 immediately terminates attempts for this key and cancels any sibling task.
        """
        call_timeout = self.timeout_for_provider(key_entry.provider)
        hedge_delay = self.aistudio_hedge_delay_seconds
        remaining = list(eligible_models)
        in_flight: dict[asyncio.Task[dict[str, Any]], _InFlightAttempt] = {}
        launch_seq = 0
        hedge_triggered = False

        auth_invalid = False
        saw_forbidden = False
        saw_bad_request = False
        bad_request_models: list[str] = []
        saw_blocked = False
        saw_retryable = False

        def launch_next() -> str:
            nonlocal launch_seq
            model = remaining.pop(0)
            task = asyncio.create_task(
                self._attempt_single(
                    key_entry=key_entry,
                    model=model,
                    payload=payload,
                    user_id=user_id,
                    channel_id=channel_id,
                    timeout_seconds=call_timeout,
                )
            )
            in_flight[task] = _InFlightAttempt(
                launch_index=launch_seq,
                model=model,
                started_mono=time.monotonic(),
            )
            launch_seq += 1
            return model

        async def cancel_in_flight() -> list[str]:
            if not in_flight:
                return []
            ordered_items = sorted(
                in_flight.items(), key=lambda pair: pair[1].launch_index
            )
            cancelled_models = [meta.model for _, meta in ordered_items]
            tasks = [task for task, _ in ordered_items]
            in_flight.clear()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            return cancelled_models

        try:
            while in_flight or remaining:
                if not in_flight:
                    launch_next()

                if len(in_flight) == 1 and remaining and hedge_delay > 0.0:
                    sole_meta = next(iter(in_flight.values()))
                    elapsed = time.monotonic() - sole_meta.started_mono
                    wait_timeout = max(0.0, hedge_delay - elapsed)
                    done, _ = await asyncio.wait(
                        in_flight.keys(),
                        timeout=wait_timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        hedge_model = launch_next()
                        hedge_triggered = True
                        logger.info(
                            "aistudio_hedge_triggered user_id=%s channel_id=%s project_id=%s primary_model=%s hedge_model=%s delay_s=%g",
                            user_id,
                            channel_id,
                            key_entry.project_id,
                            sole_meta.model,
                            hedge_model,
                            hedge_delay,
                        )
                        continue
                else:
                    done, _ = await asyncio.wait(
                        in_flight.keys(),
                        return_when=asyncio.FIRST_COMPLETED,
                    )

                done_items = sorted(
                    ((in_flight.pop(task), task) for task in done),
                    key=lambda pair: pair[0].launch_index,
                )
                completed: list[tuple[_InFlightAttempt, dict[str, Any]]] = []
                for idx, (meta, task) in enumerate(done_items):
                    try:
                        outcome = task.result()
                    except BaseException:
                        # Retrieve remaining finished tasks to avoid unretrieved-exception warnings.
                        for _, extra_task in done_items[idx + 1 :]:
                            if extra_task.done() and not extra_task.cancelled():
                                extra_task.exception()
                        raise
                    completed.append((meta, outcome))

                winner: tuple[_InFlightAttempt, GenerateResult] | None = None
                for meta, outcome in completed:
                    if outcome["kind"] == "ok":
                        winner = (meta, outcome["result"])
                        break

                if winner is not None:
                    win_meta, win_result = winner
                    cancelled_models = await cancel_in_flight()
                    if hedge_triggered:
                        logger.info(
                            "aistudio_hedge_winner user_id=%s channel_id=%s project_id=%s winner_model=%s cancelled_models=%s elapsed_ms=%d",
                            user_id,
                            channel_id,
                            key_entry.project_id,
                            win_meta.model,
                            ",".join(cancelled_models) if cancelled_models else "none",
                            win_result.elapsed_ms,
                        )
                    return {
                        "result": win_result,
                        "auth_invalid": False,
                        "forbidden": False,
                        "bad_request": False,
                        "bad_request_models": [],
                        "blocked": False,
                        "retryable": False,
                    }

                for meta, outcome in completed:
                    kind = outcome["kind"]
                    if kind == "auth_invalid":
                        auth_invalid = True
                        remaining.clear()
                        await cancel_in_flight()
                        break
                    if kind == "forbidden":
                        saw_forbidden = True
                    elif kind == "bad_request":
                        bad_request_models.append(meta.model)
                        saw_bad_request = True
                    elif kind == "blocked":
                        saw_blocked = True
                    else:
                        saw_retryable = True

                if auth_invalid:
                    break
        finally:
            await cancel_in_flight()

        return {
            "result": None,
            "auth_invalid": auth_invalid,
            "forbidden": saw_forbidden,
            "bad_request": saw_bad_request,
            "bad_request_models": bad_request_models,
            "blocked": saw_blocked,
            "retryable": saw_retryable,
        }

    async def _attempt_single(
        self,
        *,
        key_entry: KeyEntry,
        model: str,
        payload: dict[str, Any],
        user_id: int,
        channel_id: int,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        url = key_entry.endpoint_template.format(model=model)
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": key_entry.api_key,
        }
        effective_timeout = (
            self.timeout_for_provider(key_entry.provider)
            if timeout_seconds is None
            else float(timeout_seconds)
        )
        started = time.monotonic()

        try:
            status, body = await self._post_fn(
                url, headers, payload, effective_timeout
            )
        except asyncio.CancelledError:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            logger.info(
                "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=cancelled elapsed_ms=%d",
                user_id,
                channel_id,
                key_entry.provider,
                model,
                key_entry.project_id,
                elapsed_ms,
            )
            raise
        except (asyncio.TimeoutError, TimeoutError):
            elapsed_ms = int((time.monotonic() - started) * 1000)
            logger.warning(
                "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=timeout timeout_s=%g elapsed_ms=%d",
                user_id,
                channel_id,
                key_entry.provider,
                model,
                key_entry.project_id,
                effective_timeout,
                elapsed_ms,
            )
            return {"kind": "retryable"}
        except (aiohttp.ClientError, OSError) as exc:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            logger.warning(
                "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=network_error err=%s elapsed_ms=%d",
                user_id,
                channel_id,
                key_entry.provider,
                model,
                key_entry.project_id,
                type(exc).__name__,
                elapsed_ms,
            )
            return {"kind": "retryable"}

        elapsed_ms = int((time.monotonic() - started) * 1000)

        if status == 200:
            text, err_reason = extract_reply_text(body)
            logger.info(
                "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=200 elapsed_ms=%d",
                user_id,
                channel_id,
                key_entry.provider,
                model,
                key_entry.project_id,
                elapsed_ms,
            )
            if text:
                return {
                    "kind": "ok",
                    "result": GenerateResult(
                        text=text,
                        model=model,
                        project_id=key_entry.project_id,
                        status=200,
                        elapsed_ms=elapsed_ms,
                    ),
                }
            if err_reason == "blocked":
                return {"kind": "blocked"}
            return {"kind": "retryable"}

        if status == 401:
            logger.error(
                "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=%d elapsed_ms=%d",
                user_id,
                channel_id,
                key_entry.provider,
                model,
                key_entry.project_id,
                status,
                elapsed_ms,
            )
            return {"kind": "auth_invalid"}

        if status == 403:
            logger.warning(
                "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=%d action=skip_model elapsed_ms=%d",
                user_id,
                channel_id,
                key_entry.provider,
                model,
                key_entry.project_id,
                status,
                elapsed_ms,
            )
            return {"kind": "forbidden"}

        if status == 429:
            cooldown_applied = 0.0
            if _is_vertex_provider(key_entry.provider):
                cooldown_applied = self._mark_vertex_429_cooldown(
                    key_entry.project_id, model
                )
            if cooldown_applied > 0.0:
                logger.warning(
                    "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=429 cooldown_s=%g elapsed_ms=%d",
                    user_id,
                    channel_id,
                    key_entry.provider,
                    model,
                    key_entry.project_id,
                    cooldown_applied,
                    elapsed_ms,
                )
            else:
                logger.warning(
                    "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=429 elapsed_ms=%d",
                    user_id,
                    channel_id,
                    key_entry.provider,
                    model,
                    key_entry.project_id,
                    elapsed_ms,
                )
            return {"kind": "rate_limited"}

        if 500 <= status < 600:
            logger.warning(
                "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=%d elapsed_ms=%d",
                user_id,
                channel_id,
                key_entry.provider,
                model,
                key_entry.project_id,
                status,
                elapsed_ms,
            )
            return {"kind": "retryable"}

        if status == 400 or 400 <= status < 500:
            logger.warning(
                "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=%d elapsed_ms=%d",
                user_id,
                channel_id,
                key_entry.provider,
                model,
                key_entry.project_id,
                status,
                elapsed_ms,
            )
            return {"kind": "bad_request"}

        logger.warning(
            "vertex_call user_id=%s channel_id=%s provider=%s model=%s project_id=%s status=%d elapsed_ms=%d",
            user_id,
            channel_id,
            key_entry.provider,
            model,
            key_entry.project_id,
            status,
            elapsed_ms,
        )
        return {"kind": "retryable"}
