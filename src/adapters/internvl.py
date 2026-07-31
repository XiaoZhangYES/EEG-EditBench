"""Importable local InternVL chat binding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence

from .internvl_runtime import (
    BACKEND,
    DEFAULT_GPUS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MAX_TILES,
    DEFAULT_MODEL_PATH,
    DTYPE_NAME,
    INPUT_SIZE,
    MODEL_ID,
    DemoError,
    load_image_tensor,
    load_model_and_tokenizer,
    parse_requested_gpus,
    preprocess_image_tensor,
    query_gpu_inventory,
    validate_environment,
    validate_model_path,
)


def _empty_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class PreprocessedImage:
    """CPU-side image tensor prepared for InternVL image chat."""

    image_path: str
    pixel_values: Any
    num_patches: int


def _num_patches(pixel_values: Any) -> int:
    shape = getattr(pixel_values, "shape", None)
    if shape:
        return int(shape[0])
    try:
        return len(pixel_values)
    except TypeError as exc:
        raise DemoError("预处理图片 tensor 缺少 patch 数信息。") from exc


def _move_image_tensor_to_gpu(pixel_values: Any, target_gpu: int) -> Any:
    try:
        import torch
    except ImportError as exc:
        raise DemoError("缺少 Torch 依赖，请按 README 中的独立环境说明安装。") from exc

    return pixel_values.to(
        device=torch.device(f"cuda:{target_gpu}"), dtype=torch.bfloat16
    )


class InternVLLocalChat:
    """Lazy local InternVL chat client for one model path and GPU selection."""

    def __init__(
        self,
        *,
        model_path: str = DEFAULT_MODEL_PATH,
        gpus: str = DEFAULT_GPUS,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        max_tiles: int = DEFAULT_MAX_TILES,
    ) -> None:
        self.model_path = model_path
        self.gpus = gpus
        self.max_new_tokens = max_new_tokens
        self.max_tiles = max_tiles
        self.selected_gpus: Sequence[int] | None = None
        self.estimate: dict[str, Any] | None = None
        self.model: Any | None = None
        self.tokenizer: Any | None = None

    def preflight(self) -> dict[str, Any]:
        if self.selected_gpus is not None and self.estimate is not None:
            return self.estimate

        selected_gpus = parse_requested_gpus(self.gpus)
        inventory = query_gpu_inventory()
        estimate = validate_environment(selected_gpus, inventory)
        validate_model_path(self.model_path)

        self.selected_gpus = selected_gpus
        self.estimate = estimate
        return estimate

    def load(self) -> tuple[Any, Any]:
        self.preflight()
        if self.model is None or self.tokenizer is None:
            if self.selected_gpus is None:
                raise DemoError("GPU preflight did not select any devices.")
            self.model, self.tokenizer = load_model_and_tokenizer(
                self.model_path,
                self.selected_gpus,
            )
        return self.model, self.tokenizer

    def chat_image(self, image_path: str, prompt: str) -> str:
        model, tokenizer = self.load()
        if self.selected_gpus is None:
            raise DemoError("GPU preflight did not select any devices.")

        pixel_values = load_image_tensor(
            image_path,
            input_size=INPUT_SIZE,
            max_tiles=self.max_tiles,
            target_gpu=self.selected_gpus[0],
        )
        response = model.chat(
            tokenizer,
            pixel_values,
            f"<image>\n{prompt}",
            {"do_sample": False, "max_new_tokens": self.max_new_tokens},
            history=None,
            return_history=True,
        )

        text = response[0] if isinstance(response, tuple) else response
        if not isinstance(text, str) or not text.strip():
            raise DemoError("模型返回了空响应。")
        return text.strip()

    def preprocess_image(self, image_path: str) -> PreprocessedImage:
        pixel_values = preprocess_image_tensor(
            image_path,
            input_size=INPUT_SIZE,
            max_tiles=self.max_tiles,
        )
        return PreprocessedImage(
            image_path=image_path,
            pixel_values=pixel_values,
            num_patches=_num_patches(pixel_values),
        )

    def chat_image_preprocessed(
        self, prepared_image: PreprocessedImage, prompt: str
    ) -> str:
        model, tokenizer = self.load()
        if self.selected_gpus is None:
            raise DemoError("GPU preflight did not select any devices.")

        pixel_values = _move_image_tensor_to_gpu(
            prepared_image.pixel_values,
            self.selected_gpus[0],
        )
        response = model.chat(
            tokenizer,
            pixel_values,
            f"<image>\n{prompt}",
            {"do_sample": False, "max_new_tokens": self.max_new_tokens},
            history=None,
            return_history=True,
        )

        text = response[0] if isinstance(response, tuple) else response
        if not isinstance(text, str) or not text.strip():
            raise DemoError("模型返回了空响应。")
        return text.strip()

    def chat_text(self, prompt: str) -> str:
        model, tokenizer = self.load()
        try:
            response = model.chat(
                tokenizer,
                None,
                prompt,
                {"do_sample": False, "max_new_tokens": self.max_new_tokens},
                history=None,
                return_history=False,
            )
        finally:
            _empty_cuda_cache()

        text = response[0] if isinstance(response, tuple) else response
        if not isinstance(text, str) or not text.strip():
            raise DemoError("模型返回了空响应。")
        return text.strip()

    def chat_text_batch(self, prompts: List[str]) -> List[str]:
        """Batch text-only inference using model.batch_chat().

        Args:
            prompts: List of prompt strings (no images).

        Returns:
            List of response strings, same length as *prompts*.

        Raises:
            DemoError: If any individual response is empty.
        """
        model, tokenizer = self.load()
        batch_size = len(prompts)
        if batch_size == 0:
            return []
        try:
            responses = model.batch_chat(
                tokenizer,
                pixel_values=None,
                questions=prompts,
                generation_config={
                    "do_sample": False,
                    "max_new_tokens": self.max_new_tokens,
                },
                num_patches_list=[0] * batch_size,
                history=None,
                return_history=False,
            )
        finally:
            _empty_cuda_cache()

        results: List[str] = []
        for i, text in enumerate(responses):
            if not isinstance(text, str) or not text.strip():
                raise DemoError(f"模型批量推理第 {i} 项返回了空响应。")
            results.append(text.strip())
        return results

    def runtime_base(self) -> dict[str, Any]:
        self.preflight()
        return {
            "backend": BACKEND,
            "model": MODEL_ID,
            "gpus": list(self.selected_gpus or []),
            "dtype": DTYPE_NAME,
            "max_new_tokens": self.max_new_tokens,
            "max_tiles": self.max_tiles,
        }
