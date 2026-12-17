"""Exercise notification routing, real platform IDs, and QQ detail lookups."""

from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from aiocqhttp import Event
from test_recall_buffer import make_event

from astrbot.api.message_components import Image, Plain
from astrbot.api.star import StarTools
from astrbot.core.pipeline.process_stage.stage import ProcessStage
from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import (
    AiocqhttpMessageEvent,
)
from astrbot.core.provider.entities import ProviderRequest
from data.plugins.astrbot_plugin_qq_tools.main import QQToolsPlugin
from data.plugins.astrbot_plugin_qq_tools.tools.get_message_detail import (
    GetMessageDetailTool,
)


def onebot_event(post_type="notice", **payload):
    """Build a real adapter event with a controlled OneBot raw payload."""
    event = make_event("8ddb1b456711450e87a586b98a63fbc8", "", private=True)
    event.message_obj.message = []
    raw = {
        "post_type": post_type,
        "notice_type": "notify",
        "sub_type": "input_status",
        "request_type": "friend",
        "time": 1,
        "self_id": 99,
        "user_id": 123,
        **payload,
    }
    event.message_obj.raw_message = Event.from_payload(raw) or raw
    result = AiocqhttpMessageEvent(
        "", event.message_obj, event.platform_meta, "123", SimpleNamespace()
    )
    result.is_at_or_wake_command = True
    return result


class AgentCapture:
    """Capture real process-stage dispatch without contacting a provider."""

    def __init__(self):
        self.events = []

    async def process(self, event):
        self.events.append(event)
        yield None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("private", "should_reply"), [(True, True), (True, False), (False, False)]
)
async def test_merged_message_preserves_default_reply_eligibility(
    guard, monkeypatch, private, should_reply
):
    original = make_event("10", "hello", private=private)
    original.is_at_or_wake_command = should_reply
    await guard.suppress_repeated_messages(original)
    assert original.is_stopped()

    queued = []
    adapter = SimpleNamespace(
        meta=lambda: original.platform_meta,
        create_event=lambda msg: AiocqhttpMessageEvent(
            msg.message_str, msg, original.platform_meta, msg.session_id, None
        ),
        commit_event=queued.append,
    )
    monkeypatch.setattr(
        StarTools,
        "_context",
        SimpleNamespace(platform_manager=SimpleNamespace(get_insts=lambda: [adapter])),
    )
    session = (str(original.unified_msg_origin), original.get_sender_id())
    generation = guard._buffers[session].generation
    guard._cancel_flush_locked(session)
    await guard._flush_after_delay(session, generation, 0)
    (merged,) = queued

    await guard.suppress_repeated_messages(merged)
    stage = ProcessStage()
    stage.ctx = SimpleNamespace(astrbot_config={"provider_settings": {"enable": True}})
    stage.agent_sub_stage = AgentCapture()
    assert [item async for item in stage.process(merged)] == (
        [None] if should_reply else []
    )
    assert stage.agent_sub_stage.events == ([merged] if should_reply else [])
    assert not guard._buffers
    await guard.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "post_type", ["notice", "request", "meta_event", "message_sent"]
)
async def test_non_chat_events_do_not_fall_through_to_default_llm(guard, post_type):
    event = onebot_event(post_type)
    await guard.suppress_repeated_messages(event)
    assert event.call_llm is True
    assert not event.is_stopped()
    stage = ProcessStage()
    stage.ctx = SimpleNamespace(astrbot_config={"provider_settings": {"enable": True}})
    stage.agent_sub_stage = AgentCapture()
    assert [item async for item in stage.process(event)] == []
    assert not stage.agent_sub_stage.events
    await guard.terminate()


@pytest.mark.asyncio
async def test_notice_plugins_can_still_explicitly_request_llm(guard):
    event = onebot_event()
    await guard.suppress_repeated_messages(event)
    event.set_extra("activated_handlers", [object()])

    async def notice_handler(_event):
        yield ProviderRequest(prompt="A dedicated notification reply")

    stage = ProcessStage()
    stage.ctx = SimpleNamespace(astrbot_config={"provider_settings": {"enable": True}})
    stage.agent_sub_stage = AgentCapture()
    stage.star_request_sub_stage = SimpleNamespace(process=notice_handler)
    assert [item async for item in stage.process(event)] == [None]
    assert stage.agent_sub_stage.events == [event]
    await guard.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "post_type", ["notice", "request", "meta_event", "message_sent"]
)
async def test_qq_tools_never_injects_internal_ids_for_non_chat_events(post_type):
    plugin = QQToolsPlugin.__new__(QQToolsPlugin)
    plugin.poke_notice_cache = deque(maxlen=10)
    plugin._on_message_internal = AsyncMock()
    event = onebot_event(post_type)
    await plugin.on_all_events(event)
    plugin._on_message_internal.assert_not_awaited()
    assert event.message_str == ""
    assert event.message_obj.message == []


@pytest.mark.asyncio
async def test_poke_cache_and_explicit_default_llm_choice_are_preserved(guard):
    event = onebot_event(sub_type="poke", target_id=99)
    await guard.suppress_repeated_messages(event)
    event.should_call_llm(False)
    plugin = QQToolsPlugin.__new__(QQToolsPlugin)
    plugin.poke_notice_cache = deque(maxlen=10)
    plugin._on_message_internal = AsyncMock()
    await plugin.on_all_events(event)
    assert len(plugin.poke_notice_cache) == 1
    assert event.call_llm is False
    assert not event.is_stopped()
    await guard.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_parts", [[], [Plain("")], [Plain("   ")]])
async def test_empty_chat_blocks_default_llm_but_keeps_image_only_messages(
    guard, empty_parts
):
    empty = make_event("10", "", private=True)
    empty.message_obj.message = empty_parts
    await guard.suppress_repeated_messages(empty)
    assert empty.call_llm is True
    image = make_event("11", "", private=True)
    image.message_obj.message = [Image.fromBase64("aW1hZ2U=")]
    await guard.suppress_repeated_messages(image)
    session = (str(image.unified_msg_origin), image.get_sender_id())
    buffer = guard._buffers[session]
    guard._cancel_flush_locked(session)
    with patch(
        "data.plugins.astrbot_plugin_message_guard.main.StarTools.create_event",
        new_callable=AsyncMock,
    ) as submit:
        await guard._flush_after_delay(session, buffer.generation, 0)
        synthetic = submit.await_args.args[0]
        assert synthetic.message_id == "11"
        assert any(
            isinstance(part, Image) and part.file.startswith("base64://")
            for part in synthetic.message
        )
    await guard.terminate()


@pytest.mark.asyncio
async def test_missing_platform_id_stays_empty_in_merged_event(guard):
    event = make_event("", "A real message", private=True)
    await guard.suppress_repeated_messages(event)
    session = (str(event.unified_msg_origin), event.get_sender_id())
    buffer = guard._buffers[session]
    guard._cancel_flush_locked(session)
    with patch(
        "data.plugins.astrbot_plugin_message_guard.main.StarTools.create_event",
        new_callable=AsyncMock,
    ) as submit:
        await guard._flush_after_delay(session, buffer.generation, 0)
        assert submit.await_args.args[0].message_id == ""
    await guard.terminate()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value, expected",
    [
        ("123", 123),
        ("-42", -42),
        ("[MSG_ID:-42]", -42),
        ("MSG_ID:123", 123),
        ("123_456", 123),
    ],
)
async def test_detail_tool_normalizes_supported_onebot_ids(value, expected):
    tool = GetMessageDetailTool(SimpleNamespace(config={}))
    response = {
        "message_id": expected,
        "message": [{"type": "text", "data": {"text": "hello"}}],
    }
    with patch(
        "data.plugins.astrbot_plugin_qq_tools.tools.get_message_detail.call_onebot",
        new_callable=AsyncMock,
        return_value=response,
    ) as rpc:
        result = await tool._get_message_detail(
            object(), value, fetch_reply_chain=False
        )
        assert result["message_id"] == str(expected)
        assert rpc.await_args.kwargs["message_id"] == expected


@pytest.mark.asyncio
async def test_internal_uuid_is_rejected_without_platform_error_log():
    tool = GetMessageDetailTool(SimpleNamespace(config={}))
    context = SimpleNamespace(context=SimpleNamespace(event=onebot_event()))
    with (
        patch(
            "data.plugins.astrbot_plugin_qq_tools.tools.get_message_detail.call_onebot",
            new_callable=AsyncMock,
        ) as rpc,
        patch(
            "data.plugins.astrbot_plugin_qq_tools.tools.get_message_detail.logger.error"
        ) as log,
    ):
        result = await tool.call(context, message_id="8ddb1b456711450e87a586b98a63fbc8")
        assert "消息ID格式错误" in result
        rpc.assert_not_awaited()
        log.assert_not_called()
