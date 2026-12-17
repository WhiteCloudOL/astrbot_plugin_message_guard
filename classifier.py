"""Optional ONNX sentence-completeness classifier with CPU/GPU fallback."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any

from astrbot.api import logger


class SentenceClassifier:
    """Lazy-load a ModelScope ONNX classifier without blocking the event loop."""

    _REPOSITORIES = {
        "small": "advent259141/astrbot_debouncer_small",
        "normal": "advent259141/astrbot_debouncer_normal",
    }

    def __init__(
        self,
        data_dir: Path,
        model_type: str,
        execution_provider: str,
        auto_download: bool,
    ) -> None:
        self.data_dir = data_dir
        self.model_type = model_type if model_type in self._REPOSITORIES else "small"
        self.execution_provider = execution_provider
        self.auto_download = auto_download
        self._classifier: Any = None
        self._load_lock = asyncio.Lock()

    async def predict(self, text: str) -> float | None:
        """Return SEND probability, or ``None`` when optional dependencies fail."""
        if not text.strip():
            return None
        if self._classifier is False:
            return None
        try:
            await self._ensure_loaded()
            return await asyncio.to_thread(self._predict_sync, text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("[消息防抖] 完整度模型不可用，已回退到计时防抖：%s", exc)
            self._classifier = False
            return None

    async def _ensure_loaded(self) -> None:
        async with self._load_lock:
            if self._classifier is not None:
                if self._classifier is False:
                    raise RuntimeError(
                        "classifier disabled after previous load failure"
                    )
                return
            self._classifier = await asyncio.to_thread(self._load_sync)
            logger.info(
                "Loaded sentence classifier model=%s providers=%s",
                self.model_type,
                self._classifier[1].get_providers(),
            )

    def _load_sync(self) -> tuple[Any, Any, Any]:
        # Importing ML packages and creating the ONNX session can both take seconds.
        try:
            import numpy as np
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                f"Classifier import failed ({exc}). Install requirements-classifier.txt "
                "or requirements-gpu.txt in AstrBot's Python environment."
            ) from exc

        model_dir = self.data_dir / "models" / self.model_type
        model_path = model_dir / "model.onnx"
        tokenizer_dir = model_dir / "tokenizer"
        if not model_path.exists() or not tokenizer_dir.exists():
            if not self.auto_download:
                raise FileNotFoundError(f"classifier model is missing: {model_dir}")
            self._download(model_dir)
        if not model_path.exists() or not tokenizer_dir.exists():
            raise FileNotFoundError(f"classifier model is incomplete: {model_dir}")

        session = ort.InferenceSession(str(model_path), providers=self._providers(ort))
        tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), local_files_only=True
        )
        return np, session, tokenizer

    def _providers(self, ort: Any) -> list[str]:
        available = set(ort.get_available_providers())
        if self.execution_provider == "cuda":
            if "CUDAExecutionProvider" not in available:
                logger.warning("[消息防抖] CUDA 不可用，已回退到 CPU")
                return ["CPUExecutionProvider"]
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if self.execution_provider == "cpu":
            return ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _predict_sync(self, text: str) -> float:
        np, session, tokenizer = self._classifier
        inputs = tokenizer(
            text,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=128,
        )
        outputs = session.run(
            ["logits"],
            {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"],
            },
        )
        logits = outputs[0]
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_logits = np.exp(shifted)
        probabilities = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        return float(probabilities[0][1])

    def _download(self, model_dir: Path) -> None:
        try:
            from modelscope.hub.snapshot_download import snapshot_download
        except ImportError as exc:
            raise RuntimeError("install modelscope to download the classifier") from exc
        cache_dir = self.data_dir / ".cache"
        source = Path(
            snapshot_download(
                self._REPOSITORIES[self.model_type],
                cache_dir=str(cache_dir),
            )
        )
        source_model = source / "model" / "model.onnx"
        source_tokenizer = source / "tokenizer"
        if not source_model.exists() or not source_tokenizer.exists():
            raise FileNotFoundError("downloaded classifier files are incomplete")
        model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_model, model_dir / "model.onnx")
        shutil.copytree(source_tokenizer, model_dir / "tokenizer", dirs_exist_ok=True)
