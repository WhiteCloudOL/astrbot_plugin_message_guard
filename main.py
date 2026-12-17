"""Debounce incoming LLM requests and suppress repeated message loops."""

from __future__ import annotations

import asyncio
import copy
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import At, Image, Plain, Reply
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, StarTools

from .classifier import SentenceClassifier
from .signatures import message_signature
from .state import DuplicateState, SessionBuffer


class MessageGuardPlugin(Star):
    """Suppress duplicate loops and merge bursty messages per conversation."""

    # The whitelist plugin runs first at 300000.  This guard then runs at
    # 290000, ahead of companion/proactive observers, without modifying those
    # plugins' own priorities.
    _PRIORITY = 290000
    _MAX_COMPONENTS = 200
    _MAX_MEDIA_BYTES_PER_IMAGE = 8 * 1024 * 1024
    _MAX_MEDIA_BYTES_PER_BUFFER = 32 * 1024 * 1024
    _MAX_BLOCKED_SIGNATURES = 32
    _SYNTHETIC_MARKER = "_astrbot_message_guard_merged"

    def __init__(self, context: Context, config: AstrBotConfig) -> None:
        """Initialize bounded runtime state from plugin configuration.

        Args:
            context: AstrBot plugin context.
            config: User-provided plugin configuration.
        """
        super().__init__(context)
        raw_config: Mapping[str, Any] = config if isinstance(config, Mapping) else {}
        if not isinstance(config, Mapping):
            logger.error("[消息防抖] 插件配置不是对象，已使用安全默认值")

        self.enabled = self._bool_config(raw_config, "enabled", True)
        self.debounce_seconds = self._float_config(
            raw_config, "debounce_seconds", 1.0, 0.1, 30.0
        )
        self.max_debounce_seconds = self._float_config(
            raw_config, "max_debounce_seconds", 30.0, 0.1, 300.0
        )
        self.repeat_threshold = self._int_config(
            raw_config, "repeat_threshold", 3, 2, 20
        )
        usage_scope = str(raw_config.get("usage_scope", "both")).strip().lower()
        if usage_scope not in {"both", "group", "private"}:
            logger.warning(
                "[消息防抖] usage_scope 配置无效：%r，已使用 both", usage_scope
            )
            usage_scope = "both"
        self.usage_scope = usage_scope
        self.merge_separator = str(raw_config.get("merge_separator", "\n"))
        self.merge_separator = self.merge_separator.replace("\\n", "\n").replace(
            "\\t", "\t"
        )
        self.max_messages = self._int_config(
            raw_config, "max_messages_per_session", 20, 2, 100
        )
        self.max_sessions = self._int_config(
            raw_config, "max_sessions", 1000, 16, 10000
        )
        self.session_ttl = self._int_config(
            raw_config, "session_ttl_seconds", 3600, 60, 86400
        )
        self.classifier_enabled = self._bool_config(
            raw_config, "classifier_enabled", True
        )
        model_type = str(raw_config.get("model_type", "small")).strip().lower()
        if model_type not in {"small", "normal"}:
            logger.warning("[消息防抖] 模型规格无效：%r，已使用 small", model_type)
            model_type = "small"
        provider = str(raw_config.get("execution_provider", "cpu")).strip().lower()
        if provider not in {"auto", "cpu", "cuda"}:
            logger.warning("[消息防抖] 执行设备配置无效：%r，已使用 cpu", provider)
            provider = "cpu"
        self.classifier_threshold = self._float_config(
            raw_config, "classifier_threshold", 0.8, 0.0, 1.0
        )
        self.classifier_short_delay = self._float_config(
            raw_config, "classifier_short_delay", 1.0, 0.1, 30.0
        )
        self.classifier = (
            SentenceClassifier(
                StarTools.get_data_dir("astrbot_plugin_message_guard"),
                model_type,
                provider,
                self._bool_config(raw_config, "auto_download_model", True),
            )
            if self.classifier_enabled
            else None
        )

        self._buffers: dict[tuple[str, str], SessionBuffer] = {}
        self._duplicates: dict[tuple[str, str], DuplicateState] = {}
        self._flush_tasks: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._skip_message_ids: set[str] = set()
        self._state_lock = asyncio.Lock()
        self._cleanup_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._terminating = False

        try:
            runtime_config = context.get_config()
            configured_prefixes = runtime_config.get("wake_prefix", [])
            if isinstance(configured_prefixes, str):
                configured_prefixes = [configured_prefixes]
            self._wake_prefixes = tuple(
                prefix.strip()
                for prefix in (configured_prefixes or [])
                if isinstance(prefix, str) and prefix.strip()
            )
            plugin_set = runtime_config.get("plugin_set", ["*"])
            if (
                isinstance(plugin_set, list)
                and "*" not in plugin_set
                and "astrbot_plugin_message_guard" not in plugin_set
            ):
                logger.warning(
                    "[消息防抖] 当前配置的 plugin_set 未包含本插件；"
                    "请在实际会话配置中启用，或设置为 ['*']"
                )
        except (AttributeError, TypeError):
            self._wake_prefixes = ()
            logger.debug("[消息防抖] 无法读取 plugin_set，跳过启用诊断")

        logger.info(
            "[消息防抖] 插件加载完成：启用=%s，窗口=%.2f秒，最大等待=%.2f秒，重复阈值=%d，"
            "范围=%s，最大会话数=%d",
            self.enabled,
            self.debounce_seconds,
            self.max_debounce_seconds,
            self.repeat_threshold,
            self.usage_scope,
            self.max_sessions,
        )
        logger.debug("[消息防抖] 配置快照：%s", dict(raw_config))

    @staticmethod
    def _bool_config(config: Mapping[str, Any], key: str, default: bool) -> bool:
        value = config.get(key, default)
        if isinstance(value, bool):
            return value
        logger.warning("[消息防抖] 配置项 %s 必须是布尔值，已使用 %s", key, default)
        return default

    @staticmethod
    def _float_config(
        config: Mapping[str, Any],
        key: str,
        default: float,
        minimum: float,
        maximum: float,
    ) -> float:
        try:
            value = float(config.get(key, default))
        except (TypeError, ValueError):
            logger.warning("[消息防抖] 配置项 %s 必须是数字，已使用 %.2f", key, default)
            return default
        if not minimum <= value <= maximum:
            logger.warning(
                "[消息防抖] 配置项 %s 超出范围 [%.2f, %.2f]，已自动限制",
                key,
                minimum,
                maximum,
            )
        return max(minimum, min(value, maximum))

    @staticmethod
    def _int_config(
        config: Mapping[str, Any], key: str, default: int, minimum: int, maximum: int
    ) -> int:
        try:
            value = int(config.get(key, default))
        except (TypeError, ValueError):
            logger.warning("[消息防抖] 配置项 %s 必须是整数，已使用 %d", key, default)
            return default
        if not minimum <= value <= maximum:
            logger.warning(
                "[消息防抖] 配置项 %s 超出范围 [%d, %d]，已自动限制",
                key,
                minimum,
                maximum,
            )
        return max(minimum, min(value, maximum))

    def _in_scope(self, event: AstrMessageEvent) -> bool:
        """Return whether the event belongs to the configured chat scope."""
        if self.usage_scope == "both":
            return True
        is_private = event.is_private_chat()
        return is_private if self.usage_scope == "private" else not is_private

    def _evict_sessions_locked(self) -> None:
        """Evict the oldest sessions when the configured capacity is exceeded."""
        session_keys = set(self._buffers) | set(self._duplicates)
        while len(session_keys) > self.max_sessions:
            session_key = min(
                session_keys,
                key=lambda item: min(
                    self._buffers[item].updated_at
                    if item in self._buffers
                    else float("inf"),
                    self._duplicates[item].updated_at
                    if item in self._duplicates
                    else float("inf"),
                ),
            )
            task = self._flush_tasks.pop(session_key, None)
            if task and not task.done():
                task.cancel()
            buffer = self._buffers.pop(session_key, None)
            if buffer:
                buffer.clear()
            self._duplicates.pop(session_key, None)
            logger.debug("[消息防抖] 已清理最旧会话状态：%s", session_key)
            session_keys.discard(session_key)

    def _cancel_flush_locked(self, session_key: tuple[str, str]) -> None:
        task = self._flush_tasks.pop(session_key, None)
        if task and not task.done():
            task.cancel()

    async def _snapshot_components(
        self, event: AstrMessageEvent, existing_media_bytes: int = 0
    ) -> tuple[list[Any], int]:
        """Copy components and inline bounded image data for delayed events."""
        components: list[Any] = []
        media_bytes = 0
        message_obj = getattr(event, "message_obj", None)
        source_components = getattr(message_obj, "message", None) or ()
        for index, source in enumerate(source_components):
            if index >= self._MAX_COMPONENTS:
                break
            try:
                component = copy.deepcopy(source)
            except Exception:
                component = source
            if isinstance(component, Image):
                remaining = self._MAX_MEDIA_BYTES_PER_BUFFER - (
                    existing_media_bytes + media_bytes
                )
                if remaining > 0:
                    try:
                        encoded = await component.convert_to_base64()
                        encoded_size = len(encoded.encode("ascii", errors="ignore"))
                        if encoded_size <= min(
                            self._MAX_MEDIA_BYTES_PER_IMAGE,
                            remaining,
                        ):
                            component.file = f"base64://{encoded}"
                            component.url = ""
                            component.path = ""
                            media_bytes += encoded_size
                        else:
                            logger.warning(
                                "[消息防抖] 图片数据超过合并缓存上限，保留原引用：大小=%dKB",
                                encoded_size // 1024,
                            )
                    except Exception as exc:
                        logger.warning(
                            "[消息防抖] 图片转码失败，合并事件可能无法识图：%s",
                            exc,
                        )
                else:
                    logger.warning("[消息防抖] 合并批次图片缓存已达上限，跳过图片内联")
            elif isinstance(component, Reply) and component.chain:
                for reply_component in component.chain:
                    if not isinstance(reply_component, Image):
                        continue
                    remaining = self._MAX_MEDIA_BYTES_PER_BUFFER - (
                        existing_media_bytes + media_bytes
                    )
                    if remaining <= 0:
                        break
                    try:
                        encoded = await reply_component.convert_to_base64()
                        encoded_size = len(encoded.encode("ascii", errors="ignore"))
                        if encoded_size <= min(
                            self._MAX_MEDIA_BYTES_PER_IMAGE,
                            remaining,
                        ):
                            reply_component.file = f"base64://{encoded}"
                            reply_component.url = ""
                            reply_component.path = ""
                            media_bytes += encoded_size
                    except Exception as exc:
                        logger.warning(
                            "[消息防抖] 引用图片转码失败，合并事件可能无法识图：%s",
                            exc,
                        )
            components.append(component)
        return components, media_bytes

    @filter.event_message_type(filter.EventMessageType.ALL, priority=_PRIORITY)
    async def suppress_repeated_messages(self, event: AstrMessageEvent) -> None:
        """Stop any handler from replying to a repeated message loop.

        Args:
            event: Incoming message event from any adapter.
        """
        if self._terminating or not self.enabled or not self._in_scope(event):
            return
        message_obj = getattr(event, "message_obj", None)
        raw_message = getattr(message_obj, "raw_message", None)
        if isinstance(raw_message, Mapping) and raw_message.get(self._SYNTHETIC_MARKER):
            # StarTools.create_event() sets is_wake, but the default LLM path
            # checks the separate reply trigger set on the original messages.
            if raw_message.get("is_at_or_wake_command") is True:
                event.is_at_or_wake_command = True
            message_id = str(getattr(event.message_obj, "message_id", ""))
            if message_id:
                async with self._state_lock:
                    self._skip_message_ids.discard(message_id)
            logger.debug(
                "[消息防抖] 检测到合并事件，放行后续插件：会话=%s",
                event.unified_msg_origin,
            )
            return
        if (
            isinstance(raw_message, Mapping)
            and raw_message.get("post_type")
            and raw_message.get("post_type") != "message"
        ):
            # Dedicated handlers may still process notices and explicitly request
            # an LLM response. Only disable the host's automatic chat fallback.
            event.should_call_llm(True)
            if raw_message.get("notice_type") in {"group_recall", "friend_recall"}:
                recalled_id = str(raw_message.get("message_id", ""))
                session_key = (
                    str(event.unified_msg_origin),
                    str(raw_message.get("user_id") or event.get_sender_id()),
                )
                async with self._state_lock:
                    buffer = self._buffers.get(session_key)
                    if (
                        buffer
                        and recalled_id
                        and buffer.remove_message(recalled_id, self._MAX_COMPONENTS)
                    ):
                        self._duplicates.pop(session_key, None)
                        if not buffer.events:
                            self._cancel_flush_locked(session_key)
                            self._buffers.pop(session_key, None)
                        logger.info(
                            "[MessageGuard] Removed recalled message from pending buffer: session=%s",
                            session_key,
                        )
            logger.debug(
                "[消息防抖] 非聊天事件，跳过防抖与防重复：类型=%s，会话=%s",
                raw_message.get("post_type"),
                event.unified_msg_origin,
            )
            return
        command_text = ""
        command_components = list(getattr(message_obj, "message", None) or [])
        self_id = str(event.get_self_id() or "")
        for component in command_components:
            if isinstance(component, At):
                if not command_text and str(getattr(component, "qq", "")) == self_id:
                    continue
                break
            if isinstance(component, Plain):
                command_text = str(component.text or "").lstrip()
                if command_text:
                    break
                break
            break
        if not command_text:
            command_text = str(event.message_str or "").lstrip()
        if self._wake_prefixes and any(
            command_text.startswith(prefix) for prefix in self._wake_prefixes
        ):
            logger.debug(
                "[消息防抖] 检测到唤醒前缀指令，直接放行：会话=%s，前缀=%s",
                event.unified_msg_origin,
                next(
                    prefix
                    for prefix in self._wake_prefixes
                    if command_text.startswith(prefix)
                ),
            )
            return
        # Only guard ordinary chat content.  Join requests, poke events,
        # reactions, commands with special components, and other platform
        # events must continue to their dedicated plugins untouched.
        message_components = list(getattr(message_obj, "message", None) or [])
        if message_components:
            if not all(
                isinstance(component, (Plain, Image))
                for component in message_components
            ):
                logger.debug(
                    "[消息防抖] 非文本/图片消息，跳过防抖与防重复：会话=%s",
                    event.unified_msg_origin,
                )
                return
        if not (event.message_str or "").strip() and not any(
            not isinstance(component, Plain) or component.text.strip()
            for component in message_components
        ):
            event.should_call_llm(True)
            logger.debug(
                "[消息防抖] 空消息事件，跳过防抖与防重复：会话=%s",
                event.unified_msg_origin,
            )
            return
        logger.debug(
            "[消息防抖] 收到消息事件：会话=%s，文本长度=%d",
            event.unified_msg_origin,
            len(event.message_str or ""),
        )
        sender_id = event.get_sender_id()
        if not sender_id:
            return
        delay = self.debounce_seconds
        completeness: float | None = None
        if self.classifier and (event.message_str or "").strip():
            completeness = await self.classifier.predict(event.message_str)
            if completeness is not None:
                logger.debug(
                    "[消息防抖] 句子完整度=%.3f，会话=%s",
                    completeness,
                    event.unified_msg_origin,
                )
        message_id = str(getattr(message_obj, "message_id", ""))
        async with self._state_lock:
            if message_id and message_id in self._skip_message_ids:
                self._skip_message_ids.discard(message_id)
                logger.debug("[消息防抖] 通过内部消息编号放行合并事件：%s", message_id)
                return
            session_key = (str(event.unified_msg_origin), sender_id)
            signature = message_signature(event)
            previous = self._duplicates.get(session_key)
            now = time.monotonic()
            if previous and not isinstance(previous.blocked_signatures, OrderedDict):
                # Migrate state created by an older hot-reloaded plugin build.
                legacy_blocks = previous.blocked_signatures
                previous.blocked_signatures = OrderedDict(
                    legacy_blocks if isinstance(legacy_blocks, Mapping) else ()
                )
            if previous and signature in previous.blocked_signatures:
                previous.blocked_signatures.move_to_end(signature)
                previous.updated_at = now
                event.stop_event()
                event.should_call_llm(True)
                logger.info(
                    "[消息防抖] 已拦截封禁状态下的重复消息：会话=%s",
                    session_key,
                )
                self._evict_sessions_locked()
                return
            if previous and previous.signature == signature:
                previous.count += 1
                previous.updated_at = now
            else:
                blocked_signatures = (
                    previous.blocked_signatures
                    if previous is not None
                    else OrderedDict()
                )
                previous = DuplicateState(
                    signature,
                    1,
                    now,
                    blocked_signatures,
                )
                self._duplicates[session_key] = previous
            if previous.count >= self.repeat_threshold:
                previous.blocked_signatures[signature] = None
                previous.blocked_signatures.move_to_end(signature)
                while len(previous.blocked_signatures) > self._MAX_BLOCKED_SIGNATURES:
                    previous.blocked_signatures.popitem(last=False)
                event.stop_event()
                # AstrBot's process stage enters the default LLM path when
                # ``call_llm`` is false, so ``True`` is the stop value here.
                event.should_call_llm(True)
                logger.info(
                    "[消息防抖] 已达到重复阈值并封禁消息：会话=%s，连续次数=%d",
                    session_key,
                    previous.count,
                )
            else:
                # Stop the original event immediately.  Debouncing in the
                # later LLM hook is too late because other plugin handlers
                # may already have consumed the event.
                buffer = self._buffers.get(session_key)
                if buffer is None:
                    buffer = SessionBuffer()
                    self._buffers[session_key] = buffer
                was_empty = not buffer.events
                stable_components, media_bytes = await self._snapshot_components(
                    event,
                    existing_media_bytes=buffer.media_bytes,
                )
                buffer.add(
                    event,
                    self.max_messages,
                    self._MAX_COMPONENTS,
                    components_override=stable_components,
                    media_bytes=media_bytes,
                )
                if (
                    completeness is not None
                    and completeness >= self.classifier_threshold
                    and len(buffer.events) == 1
                ):
                    delay = min(delay, self.classifier_short_delay)
                started_at = getattr(buffer, "started_at", buffer.updated_at)
                elapsed = max(0.0, time.monotonic() - started_at)
                remaining = max(0.0, self.max_debounce_seconds - elapsed)
                delay = min(delay, remaining)
                self._cancel_flush_locked(session_key)
                self._flush_tasks[session_key] = asyncio.create_task(
                    self._flush_after_delay(
                        session_key,
                        buffer.generation,
                        delay,
                    )
                )
                event.stop_event()
                event.should_call_llm(True)
                logger.debug(
                    "[消息防抖] 防抖%s：会话=%s，已缓存=%d，代数=%d，等待=%.2f秒",
                    "开始" if was_empty else "继续",
                    session_key,
                    len(buffer.events),
                    buffer.generation,
                    delay,
                )
            self._evict_sessions_locked()

    @filter.on_astrbot_loaded()
    async def on_astrbot_loaded(self) -> None:
        """Start periodic cleanup for stale sessions and task markers."""
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
            logger.debug("[消息防抖] 后台清理任务已启动")
        if self.classifier:
            task = asyncio.create_task(self._preload_classifier())
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def _preload_classifier(self) -> None:
        """Warm up the optional classifier without preventing plugin startup."""
        try:
            await self.classifier.predict("hello")  # type: ignore[union-attr]
        except Exception as exc:
            logger.warning(
                "[消息防抖] 完整度模型预加载失败，使用计时防抖：%s",
                exc,
            )

    @filter.on_llm_request(priority=_PRIORITY)
    async def handle_llm_request(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        """Record that an internally merged event reached the LLM pipeline.

        Args:
            event: Incoming message event.
            req: Provider request generated for the event.
        """
        del (
            req
        )  # The original event is stopped; a merged event creates its own request.
        if self._terminating or not self.enabled or not self._in_scope(event):
            return

        raw_message = getattr(event.message_obj, "raw_message", None)
        if isinstance(raw_message, Mapping) and raw_message.get(self._SYNTHETIC_MARKER):
            logger.debug(
                "[消息防抖] 合并事件进入 LLM 流程：会话=%s",
                event.unified_msg_origin,
            )

    async def _flush_after_delay(
        self, session_key: tuple[str, str], generation: int, delay: float
    ) -> None:
        """Flush a stable buffer by submitting one synthetic AstrBot event."""
        synthetic_id = ""
        try:
            await asyncio.sleep(delay)
            async with self._state_lock:
                buffer = self._buffers.get(session_key)
                if not buffer or buffer.generation != generation:
                    return
                self._buffers.pop(session_key, None)
                current_task = asyncio.current_task()
                if self._flush_tasks.get(session_key) is current_task:
                    self._flush_tasks.pop(session_key, None)
                events = list(buffer.events)
                components = list(buffer.components)
                text = self.merge_separator.join(
                    item for item in buffer.texts if item
                ).strip()
                buffer.clear()

            if not events:
                return
            original = events[-1]
            source_ids = [
                str(item.message_obj.message_id).strip()
                for item in events
                if getattr(item.message_obj, "message_id", None) not in (None, "")
                and str(item.message_obj.message_id).strip()
            ]
            message_id = source_ids[-1] if source_ids else ""
            synthetic = await StarTools.create_message(
                type=str(
                    getattr(getattr(original.message_obj, "type", None), "value", "")
                    or getattr(original.message_obj, "type", "FriendMessage")
                ),
                self_id=str(original.get_self_id() or ""),
                session_id=str(original.session_id),
                sender=getattr(original.message_obj, "sender", None),
                message=components or [Plain(text)],
                message_str=text,
                message_id=message_id,
                raw_message={
                    self._SYNTHETIC_MARKER: True,
                    "is_at_or_wake_command": any(
                        item.is_at_or_wake_command for item in events
                    ),
                    "source_session": session_key[0],
                    "merged_count": len(events),
                    "source_message_ids": source_ids,
                },
                group_id=str(original.get_group_id() or ""),
            )
            # Keep missing platform IDs empty instead of exposing a generated UUID.
            synthetic.message_id = message_id
            synthetic_id = str(synthetic.message_id)
            async with self._state_lock:
                self._skip_message_ids.add(synthetic_id)
                if len(self._skip_message_ids) > self.max_sessions * 2:
                    self._skip_message_ids.clear()
            await StarTools.create_event(
                synthetic,
                platform=str(
                    original.get_platform_id() or original.get_platform_name()
                ),
                is_wake=True,
            )
            logger.info(
                "[消息防抖] 防抖合并完成，已提交合并事件：会话=%s，合并消息数=%d",
                session_key,
                len(events),
            )
        except asyncio.CancelledError:
            logger.debug("[消息防抖] 合并任务已取消：会话=%s", session_key)
        except Exception:
            if synthetic_id:
                async with self._state_lock:
                    self._skip_message_ids.discard(synthetic_id)
            logger.exception("[消息防抖] 提交合并事件失败：会话=%s", session_key)

    async def _cleanup_loop(self) -> None:
        """Periodically remove stale state to keep memory bounded."""
        interval = max(30.0, min(self.session_ttl / 2, 300.0))
        try:
            while not self._terminating:
                await asyncio.sleep(interval)
                cutoff = time.monotonic() - self.session_ttl
                async with self._state_lock:
                    stale = {
                        session_key
                        for session_key, buffer in self._buffers.items()
                        if buffer.updated_at < cutoff
                    }
                    for session_key in stale:
                        self._cancel_flush_locked(session_key)
                        buffer = self._buffers.pop(session_key, None)
                        if buffer:
                            buffer.clear()
                    for session_key, state in list(self._duplicates.items()):
                        if state.updated_at < cutoff:
                            if state.blocked_signatures:
                                # Keep permanent per-session blocks while
                                # releasing the inactive consecutive counter.
                                state.signature = ""
                                state.count = 0
                                state.updated_at = time.monotonic()
                            else:
                                self._duplicates.pop(session_key, None)
                    if stale:
                        logger.debug("[消息防抖] 已清理过期会话：%d 个", len(stale))
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("[消息防抖] 会话状态清理失败")

    async def terminate(self) -> None:
        """Cancel background tasks and release all retained message references."""
        self._terminating = True
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
        for task in self._background_tasks:
            if not task.done():
                task.cancel()
        async with self._state_lock:
            for task in self._flush_tasks.values():
                if not task.done():
                    task.cancel()
            self._flush_tasks.clear()
            for buffer in self._buffers.values():
                buffer.clear()
            self._buffers.clear()
            self._duplicates.clear()
            self._skip_message_ids.clear()
        if self._cleanup_task:
            await asyncio.gather(self._cleanup_task, return_exceptions=True)
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
            self._background_tasks.clear()
        logger.info("[消息防抖] 插件已停止，运行状态已释放")
