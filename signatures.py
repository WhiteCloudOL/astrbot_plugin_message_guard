"""Stable, bounded fingerprints for AstrBot message components."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from astrbot.core.utils.media_utils import file_uri_to_path, is_file_uri

_MAX_INLINE_STRING = 8192
_MAX_IMAGE_HASH_BYTES = 32 * 1024 * 1024


def _image_fingerprint(component: Any) -> dict[str, Any]:
    """Build a stable fingerprint for an image component.

    AstrBot normalizes incoming images to per-event temporary paths.  Using
    those paths directly makes identical images look different, so local
    files are hashed in bounded chunks while URL/base64 references retain a
    deterministic identity.
    """
    values = vars(component)
    reference = values.get("url") or values.get("file") or values.get("path")
    if not isinstance(reference, str) or not reference:
        return {"reference": str(reference or "")}
    if reference.startswith("base64://"):
        payload = reference.removeprefix("base64://").encode("ascii", errors="ignore")
        return {
            "base64": hashlib.blake2b(payload, digest_size=20).hexdigest(),
            "length": len(payload),
        }
    if reference.startswith("data:"):
        return {
            "data": hashlib.blake2b(
                reference.encode("utf-8"), digest_size=20
            ).hexdigest()
        }
    candidate = file_uri_to_path(reference) if is_file_uri(reference) else reference
    try:
        path = Path(candidate)
        if path.is_file():
            size = path.stat().st_size
            digest = hashlib.blake2b(digest_size=20)
            remaining = _MAX_IMAGE_HASH_BYTES
            with path.open("rb") as stream:
                while remaining > 0:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    digest.update(chunk)
                    remaining -= len(chunk)
            return {
                "file_hash": digest.hexdigest(),
                "size": size,
                "truncated": size > _MAX_IMAGE_HASH_BYTES,
            }
    except (OSError, ValueError):
        pass
    return {"reference": reference}


def _canonicalize(value: Any) -> Any:
    """Convert a component value into deterministic, bounded JSON data."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, bytes):
        digest = hashlib.blake2b(value, digest_size=16).hexdigest()
        return {"__bytes__": digest, "length": len(value)}
    if isinstance(value, str):
        if len(value) <= _MAX_INLINE_STRING:
            return value
        digest = hashlib.blake2b(value.encode("utf-8"), digest_size=16).hexdigest()
        return {"__string__": digest, "length": len(value)}
    if value.__class__.__name__ == "Image":
        return {"__image__": _image_fingerprint(value)}
    if isinstance(value, Mapping):
        return {
            str(key): _canonicalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_canonicalize(item) for item in value]
    if hasattr(value, "model_dump"):
        return _canonicalize(value.model_dump())
    if hasattr(value, "__dict__"):
        return _canonicalize(vars(value))
    return str(value)


def component_signature(component: Any) -> str:
    """Return a privacy-preserving fingerprint for one message component."""
    try:
        if component.__class__.__name__ == "Image":
            payload = _image_fingerprint(component)
        elif hasattr(component, "toDict"):
            payload = component.toDict()
        elif hasattr(component, "model_dump"):
            payload = component.model_dump()
        else:
            payload = vars(component)
        encoded = json.dumps(
            _canonicalize(payload),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    except Exception:
        encoded = repr(component).encode("utf-8", errors="replace")
    return hashlib.blake2b(encoded, digest_size=20).hexdigest()


def message_signature(event: Any) -> str:
    """Return a fingerprint for the complete message chain of an event."""
    components = getattr(getattr(event, "message_obj", None), "message", None)
    if not components:
        components = [getattr(event, "message_str", "") or ""]
    digest = hashlib.blake2b(digest_size=20)
    for component in components:
        digest.update(component_signature(component).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()
