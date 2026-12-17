"""Verify recalled messages cannot survive delayed message merging."""

from unittest.mock import AsyncMock, patch

import pytest

from astrbot.api.event import AstrMessageEvent
from astrbot.api.message_components import Image, Plain
from astrbot.core.platform.astrbot_message import AstrBotMessage, MessageMember
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform_metadata import PlatformMetadata
from data.plugins.astrbot_plugin_message_guard.state import SessionBuffer


def make_event(message_id, text="@miu", *, recall=False, private=False, session="123"):
    """Build a real host event with controlled OneBot payloads."""
    message = AstrBotMessage()
    message.message_id = message_id
    message.type = MessageType.FRIEND_MESSAGE if private else MessageType.GROUP_MESSAGE
    message.group_id = "" if private else session
    message.session_id = session
    message.self_id = "99"
    message.sender = MessageMember(user_id=session if private else "42")
    message.message_str = "" if recall else text
    message.message = [] if recall else [Plain(text)]
    message.raw_message = {
        "post_type": "notice" if recall else "message",
        "notice_type": "friend_recall" if private else "group_recall",
        "message_id": message_id,
    }
    return AstrMessageEvent(
        message.message_str,
        message,
        PlatformMetadata("aiocqhttp", "test", id="default"),
        session,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("private", [False, True])
async def test_recall_cancels_only_pending_message(guard, private):
    original = make_event("-390472110", private=private)
    await guard.suppress_repeated_messages(original)
    assert original.is_stopped()
    recall = make_event("-390472110", recall=True, private=private)
    await guard.suppress_repeated_messages(recall)
    assert not recall.is_stopped()
    assert (
        str(original.unified_msg_origin),
        original.get_sender_id(),
    ) not in guard._buffers
    assert not guard._flush_tasks
    with patch(
        "data.plugins.astrbot_plugin_message_guard.main.StarTools.create_event",
        new_callable=AsyncMock,
    ) as submit:
        await guard._flush_after_delay(
            (str(original.unified_msg_origin), original.get_sender_id()), 1, 0
        )
        submit.assert_not_awaited()
    await guard.terminate()


@pytest.mark.asyncio
async def test_partial_recall_preserves_other_messages_and_source_ids(guard):
    first = make_event("10", "撤回的文字")
    second = make_event("11", "留下的文字")
    await guard.suppress_repeated_messages(first)
    await guard.suppress_repeated_messages(second)
    await guard.suppress_repeated_messages(make_event("10", recall=True))
    session = (str(second.unified_msg_origin), second.get_sender_id())
    buffer = guard._buffers[session]
    guard._cancel_flush_locked(session)
    with patch(
        "data.plugins.astrbot_plugin_message_guard.main.StarTools.create_event",
        new_callable=AsyncMock,
    ) as submit:
        await guard._flush_after_delay(session, buffer.generation, 0)
        synthetic = submit.await_args.args[0]
        assert synthetic.message_str == "留下的文字"
        assert [c.text for c in synthetic.message] == ["留下的文字"]
        assert synthetic.raw_message["source_message_ids"] == ["11"]
        assert synthetic.message_id == "11"
    await guard.terminate()


@pytest.mark.asyncio
async def test_recall_in_other_conversation_does_not_remove_pending_message(guard):
    event = make_event("10")
    await guard.suppress_repeated_messages(event)
    await guard.suppress_repeated_messages(make_event("10", recall=True, session="456"))
    assert (
        len(
            guard._buffers[
                (str(event.unified_msg_origin), event.get_sender_id())
            ].events
        )
        == 1
    )
    await guard.terminate()


def test_buffer_eviction_and_recall_release_matching_media():
    buffer = SessionBuffer()
    first = make_event("1")
    second = make_event("2")
    third = make_event("3")
    buffer.add(first, 2, 200, [Image.fromBase64("AA==")], media_bytes=10)
    buffer.add(second, 2, 200, [Plain("second")], media_bytes=0)
    buffer.add(third, 2, 200, [Plain("third")], media_bytes=0)
    assert buffer.media_bytes == 0
    assert not any(isinstance(c, Image) for c in buffer.components)
    assert buffer.remove_message("2", 200)
    assert buffer.texts == [third.message_str]
    assert [c.text for c in buffer.components] == ["third"]
    buffer.clear()
    assert not buffer.component_batches
    assert not buffer.media_sizes


@pytest.mark.asyncio
async def test_interleaved_group_senders_flush_separately(guard):
    import asyncio

    first = make_event("1", "first")
    other = make_event("2", "emoji")
    other.message_obj.sender = MessageMember(user_id="88")
    last = make_event("3", "last")
    guard.debounce_seconds = 0.01
    with patch(
        "data.plugins.astrbot_plugin_message_guard.main.StarTools.create_event",
        new_callable=AsyncMock,
    ) as submit:
        for event in (first, other, last):
            await guard.suppress_repeated_messages(event)
        await asyncio.gather(*guard._flush_tasks.values())
        messages = [call.args[0] for call in submit.await_args_list]
        assert len(messages) == 2
        assert {
            msg.sender.user_id: (msg.message_str, msg.raw_message["source_message_ids"])
            for msg in messages
        } == {
            "42": (guard.merge_separator.join(["first", "last"]), ["1", "3"]),
            "88": ("emoji", ["2"]),
        }
        assert all(
            msg.raw_message["source_session"] == str(first.unified_msg_origin)
            for msg in messages
        )
    await guard.terminate()
