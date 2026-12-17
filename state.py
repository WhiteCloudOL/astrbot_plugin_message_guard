"""Bounded in-memory state used by the message guard plugin."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class SessionBuffer:
    """Messages collected during one debounce window."""

    events: list[Any] = field(default_factory=list)
    components: list[Any] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    component_batches: list[list[Any]] = field(default_factory=list)
    media_sizes: list[int] = field(default_factory=list)
    media_bytes: int = 0
    started_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)
    generation: int = 0

    def add(
        self,
        event: Any,
        max_messages: int,
        max_components: int,
        components_override: list[Any] | None = None,
        media_bytes: int = 0,
    ) -> None:
        """Append an event while enforcing memory bounds."""
        if len(self.events) >= max_messages:
            self.events.pop(0)
            if self.texts:
                self.texts.pop(0)
            self.component_batches.pop(0)
            self.media_sizes.pop(0)
        if not self.events:
            self.started_at = time.monotonic()
        self.events.append(event)
        self.texts.append(str(getattr(event, "message_str", "") or ""))

        incoming = components_override
        if incoming is None:
            incoming = list(
                getattr(getattr(event, "message_obj", None), "message", None) or []
            )
        self.component_batches.append(list(incoming or []))
        self.media_sizes.append(max(0, media_bytes))
        self.components = [c for batch in self.component_batches for c in batch][
            -max_components:
        ]
        self.media_bytes = sum(self.media_sizes)
        self.updated_at = time.monotonic()
        self.generation += 1

    def remove_message(self, message_id: str, max_components: int) -> bool:
        """Remove one recalled message and its retained media.

        Args:
            message_id: Original platform message ID.
            max_components: Maximum number of merged components.

        Returns:
            Whether a matching message was removed.
        """
        keep = [
            i
            for i, event in enumerate(self.events)
            if str(getattr(event.message_obj, "message_id", "")) != message_id
        ]
        if len(keep) == len(self.events):
            return False
        self.events = [self.events[i] for i in keep]
        self.texts = [self.texts[i] for i in keep]
        self.component_batches = [self.component_batches[i] for i in keep]
        self.media_sizes = [self.media_sizes[i] for i in keep]
        self.components = [c for batch in self.component_batches for c in batch][
            -max_components:
        ]
        self.media_bytes = sum(self.media_sizes)
        self.updated_at = time.monotonic()
        return True

    def clear(self) -> None:
        """Release references held by this buffer."""
        self.events.clear()
        self.components.clear()
        self.texts.clear()
        self.component_batches.clear()
        self.media_sizes.clear()
        self.media_bytes = 0


@dataclass(slots=True)
class DuplicateState:
    """Consecutive duplicate tracking for one session."""

    signature: str
    count: int
    updated_at: float = field(default_factory=time.monotonic)
    # Signatures that reached the configured threshold remain blocked for the
    # lifetime of this session state.  The plugin bounds this mapping when it
    # inserts new entries, so a noisy session cannot grow memory indefinitely.
    blocked_signatures: OrderedDict[str, None] = field(default_factory=OrderedDict)
