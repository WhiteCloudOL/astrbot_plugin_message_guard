"""Provide a real-host message guard with isolated runtime state."""

from types import SimpleNamespace

import pytest

from data.plugins.astrbot_plugin_message_guard.main import MessageGuardPlugin


@pytest.fixture
def guard():
    """Build a guard without external classifier downloads."""
    return MessageGuardPlugin(
        SimpleNamespace(get_config=lambda: {}),
        {"classifier_enabled": False, "debounce_seconds": 30},
    )
