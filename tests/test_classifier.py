"""Guard the optional classifier's startup and fallback behavior."""

import builtins
import sys
import threading

import pytest

from data.plugins.astrbot_plugin_message_guard.classifier import SentenceClassifier


@pytest.mark.asyncio
async def test_missing_classifier_dependency_falls_back_once_off_loop(
    tmp_path, monkeypatch
):
    """A failed import must not block the bot or repeat for every message."""
    attempts = []
    original_import = builtins.__import__

    def import_without_transformers(name, *args, **kwargs):
        if name == "transformers":
            attempts.append(threading.get_ident())
            raise ModuleNotFoundError(name, name=name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setitem(sys.modules, "numpy", object())
    monkeypatch.setitem(sys.modules, "onnxruntime", object())
    monkeypatch.setattr(builtins, "__import__", import_without_transformers)
    classifier = SentenceClassifier(tmp_path, "small", "cpu", False)
    assert await classifier.predict("hello") is None
    assert await classifier.predict("hello again") is None
    assert len(attempts) == 1
    assert attempts[0] != threading.get_ident()
