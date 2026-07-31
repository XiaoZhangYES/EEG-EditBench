#!/usr/bin/env python3
"""Describe a local image with InternVL3.5-38B via local BF16 inference."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

PROMPT = """你是一个专业的计算机视觉图像分析专家。你的任务是为“受控图像编辑”提取结构化视觉信息。请仅根据图像中可以直接观察到的内容进行分析，不要凭空推断不可见信息。

请严格按照以下 JSON 格式输出结果。如果某一项信息不存在、不明确或无法可靠判断，请将该字段设为 null、空字符串 "" 或空数组 []，不要猜测。

分析要求：
1. Object
   - 识别图像中最适合作为编辑目标的核心主体，记为 "Replaceable_Subject"。
   - 列出与主体关系密切的重要其他物体，写入 "Other_Key_Objects"。
   - 提取主体的位置与大小信息。
   - "Position" 使用相对位置描述，例如 "center", "center-left", "foreground right"。
   - 不要输出任何具体数字坐标或 bounding box。
   - "Object_Size" 使用粗粒度大小描述，例如 "small", "medium", "large"。

2. Attribute
   - "Current_Size" 描述主体当前可观察到的尺寸特征。
   - "Material_or_Texture" 描述主体可直接观察到的材质、表面纹理或毛发/斑纹等视觉质感；如果不可判断则留空。

3. State
   - "Action" 仅描述主体当前可直接观察到的动作、姿态或状态，例如 "standing", "running", "lying", "looking left"。
   - "Color" 描述主体颜色信息，尽量具体但不要过度推断。

4. Relation
   - "Spatial_Relation" 描述主体与其他物体之间的空间关系。
   - "Semantic_Relation" 描述除空间关系之外、图像中明确可见的交互关系，通常使用动作动词，例如 "looking at", "standing beside", "holding"。

5. Caption
   - 基于以上非空信息，生成一条简洁、自然、准确的英文图像描述，用于后续图像编辑。

输出要求：
- 所有字段必须保留。
- 不允许输出 JSON 之外的任何解释文字。
- 不要编造不可见属性。
- "Action" 仅描述可直接观察的动作或姿态。
- "Semantic_Relation" 仅描述图像中明确可见的交互关系。

请使用如下 JSON 模板：
{
  "Object": {
    "Replaceable_Subject": "",
    "Other_Key_Objects": [],
    "Position": "",
    "Object_Size": ""
  },
  "Attribute": {
    "Current_Size": "",
    "Material_or_Texture": ""
  },
  "State": {
    "Action": "",
    "Color": ""
  },
  "Relation": {
    "Spatial_Relation": [],
    "Semantic_Relation": []
  },
  "Caption": ""
}"""


BACKEND = "internvl-local-chat"
MODEL_ID = "OpenGVLab/InternVL3_5-38B"
DEFAULT_MODEL_PATH = os.environ.get("INTERNVL_MODEL_PATH", MODEL_ID)
DEFAULT_GPUS = "0,1,2,3,4,5,6,7"
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_MAX_TILES = 8
MAX_TILES_LIMIT = 12
INPUT_SIZE = 448
DTYPE_NAME = "bfloat16"
MIN_GPU_COUNT = 2
MAX_GPU_COUNT = 8
REQUIRED_FREE_GIB_PER_GPU = 22
REQUIRED_FREE_MIB_PER_GPU = REQUIRED_FREE_GIB_PER_GPU * 1024
FIRST_GPU_LAYER_FRACTION = 0.2
PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"


os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", PYTORCH_CUDA_ALLOC_CONF)


class DemoError(Exception):
    """A user-facing CLI error."""


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def tile_count(value: str) -> int:
    parsed = positive_int(value)
    if parsed > MAX_TILES_LIMIT:
        raise argparse.ArgumentTypeError(
            f"value must be between 1 and {MAX_TILES_LIMIT}"
        )
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Describe a local image with InternVL3.5-38B via local BF16 inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image", help="Local image path. Ignored by --estimate-only.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a local JSON envelope instead of only the description.",
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Local model directory for OpenGVLab/InternVL3_5-38B.",
    )
    parser.add_argument(
        "--gpus",
        default=DEFAULT_GPUS,
        help="Comma-separated physical GPU IDs.",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Only run the VRAM/device preflight checks; do not load the model.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=positive_int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Maximum number of generated tokens.",
    )
    parser.add_argument(
        "--max-tiles",
        type=tile_count,
        default=DEFAULT_MAX_TILES,
        help="Maximum number of dynamic image tiles. Use 12 only when needed.",
    )
    return parser


def parse_requested_gpus(raw_value: str) -> List[int]:
    parts = [part.strip() for part in raw_value.split(",") if part.strip()]
    if len(parts) < MIN_GPU_COUNT or len(parts) > MAX_GPU_COUNT:
        raise DemoError(
            f"`--gpus` 需要 {MIN_GPU_COUNT}-{MAX_GPU_COUNT} 张卡，"
            f"当前传入 {len(parts)} 个。示例: `--gpus 0,1,2,3`"
        )

    try:
        gpu_ids = [int(part) for part in parts]
    except ValueError as exc:
        raise DemoError("`--gpus` 必须是逗号分隔的整数 GPU ID。") from exc

    if len(set(gpu_ids)) != len(gpu_ids):
        raise DemoError("`--gpus` 里的 GPU ID 不能重复。")

    return gpu_ids


def query_gpu_inventory() -> Dict[int, Dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise DemoError("未找到 `nvidia-smi`，无法执行显存预检。") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        message = "调用 `nvidia-smi` 失败，无法执行显存预检。"
        if detail:
            message = f"{message}\n{detail}"
        raise DemoError(message) from exc

    inventory: Dict[int, Dict[str, Any]] = {}
    for line in completed.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            raise DemoError(f"无法解析 `nvidia-smi` 输出行: {line}")
        index, name, total_mib, free_mib = parts
        inventory[int(index)] = {
            "id": int(index),
            "name": name,
            "total_mib": int(total_mib),
            "free_mib": int(free_mib),
        }

    if not inventory:
        raise DemoError("`nvidia-smi` 没有返回任何 GPU 信息。")

    return inventory


def build_estimate(
    requested_gpus: Sequence[int], inventory: Dict[int, Dict[str, Any]]
) -> Dict[str, Any]:
    gpu_stats: List[Dict[str, Any]] = []
    for gpu_id in requested_gpus:
        info = dict(inventory[gpu_id])
        info["passes"] = info["free_mib"] >= REQUIRED_FREE_MIB_PER_GPU
        gpu_stats.append(info)

    gpu_count = len(requested_gpus)
    budget_lo = gpu_count * REQUIRED_FREE_GIB_PER_GPU
    budget_hi = budget_lo + 4  # 留 4 GiB 余量

    return {
        "passes": all(stat["passes"] for stat in gpu_stats),
        "requested_gpus": list(requested_gpus),
        "gpu_count": gpu_count,
        "required_free_gib_per_gpu": REQUIRED_FREE_GIB_PER_GPU,
        "required_free_mib_per_gpu": REQUIRED_FREE_MIB_PER_GPU,
        "budget_total_gib": [budget_lo, budget_hi],
        "gpu_stats": gpu_stats,
    }


def validate_environment(
    requested_gpus: Sequence[int], inventory: Dict[int, Dict[str, Any]]
) -> Dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise DemoError(
            "检测到 `CUDA_VISIBLE_DEVICES` 已设置。请通过 `--gpus` 指定物理卡，勿同时混用环境变量重映射。"
        )

    missing = [gpu_id for gpu_id in requested_gpus if gpu_id not in inventory]
    if missing:
        missing_text = ", ".join(str(gpu_id) for gpu_id in missing)
        raise DemoError(f"`--gpus` 中的 GPU ID 不存在: {missing_text}")

    estimate = build_estimate(requested_gpus, inventory)
    failed_stats = [stat for stat in estimate["gpu_stats"] if not stat["passes"]]
    if failed_stats:
        shortage_text = ", ".join(
            f"GPU {stat['id']} 仅剩 {stat['free_mib']} MiB" for stat in failed_stats
        )
        raise DemoError(
            "显存预检未通过："
            f"{shortage_text}。请先释放目标卡到每张至少 {REQUIRED_FREE_GIB_PER_GPU} GiB 空闲，"
            f"或改用更空闲的卡。"
        )

    return estimate


def validate_model_path(model_path: str) -> None:
    path = Path(model_path)
    if not path.exists():
        raise DemoError(
            f"模型目录不存在：{model_path}\n"
            "请先把 OpenGVLab/InternVL3_5-38B 放到该目录，或通过 `--model-path` 指向现有本地权重目录。"
        )
    if not path.is_dir():
        raise DemoError(f"`--model-path` 必须指向目录而不是文件：{model_path}")


def patch_timm_compat() -> None:
    """Provide `timm.layers` for older timm releases bundled in this env."""
    try:
        import timm.layers  # type: ignore  # noqa: F401
    except ImportError:
        try:
            from timm.models import layers as legacy_layers  # type: ignore
        except ImportError:
            return
        sys.modules["timm.layers"] = legacy_layers


def build_transform(input_size: int):
    try:
        import torchvision.transforms as transforms
        from torchvision.transforms.functional import InterpolationMode
    except ImportError as exc:
        raise DemoError(
            "缺少图像预处理依赖，请按 README 中的独立环境说明安装 `torchvision`。"
        ) from exc

    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    return transforms.Compose(
        [
            transforms.Lambda(
                lambda img: img.convert("RGB") if img.mode != "RGB" else img
            ),
            transforms.Resize(
                (input_size, input_size), interpolation=InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )


def find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: Sequence[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height

    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio

    return best_ratio


def dynamic_preprocess(
    image,
    *,
    min_num: int = 1,
    max_num: int = MAX_TILES_LIMIT,
    image_size: int = INPUT_SIZE,
    use_thumbnail: bool = False,
):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda ratio: ratio[0] * ratio[1],
    )

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio,
        target_ratios,
        orig_width,
        orig_height,
        image_size,
    )
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_image = image.resize((target_width, target_height))
    processed_images = []
    grid_width = target_width // image_size
    for block_index in range(blocks):
        box = (
            (block_index % grid_width) * image_size,
            (block_index // grid_width) * image_size,
            ((block_index % grid_width) + 1) * image_size,
            ((block_index // grid_width) + 1) * image_size,
        )
        processed_images.append(resized_image.crop(box))

    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))

    return processed_images


def preprocess_image_tensor(image_path: str, *, input_size: int, max_tiles: int):
    try:
        import torch
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise DemoError(
            "缺少图像或 Torch 依赖，请按 README 中的独立环境说明安装。"
        ) from exc

    path = Path(image_path)
    if not path.is_file():
        raise DemoError(f"图像文件不存在：{image_path}")

    transform = build_transform(input_size=input_size)

    try:
        image = Image.open(path).convert("RGB")
    except UnidentifiedImageError as exc:
        raise DemoError(f"无法识别为图片文件：{image_path}") from exc

    tiles = dynamic_preprocess(
        image,
        image_size=input_size,
        use_thumbnail=True,
        max_num=max_tiles,
    )
    return torch.stack([transform(tile) for tile in tiles])


def load_image_tensor(
    image_path: str, *, input_size: int, max_tiles: int, target_gpu: int
):
    try:
        import torch
    except ImportError as exc:
        raise DemoError("缺少 Torch 依赖，请按 README 中的独立环境说明安装。") from exc

    pixel_values = preprocess_image_tensor(
        image_path,
        input_size=input_size,
        max_tiles=max_tiles,
    )
    return pixel_values.to(
        device=torch.device(f"cuda:{target_gpu}"), dtype=torch.bfloat16
    )


def get_num_hidden_layers(config: Any) -> int:
    for attr in ("llm_config", "text_config", "language_config"):
        sub_config = getattr(config, attr, None)
        if sub_config is not None and hasattr(sub_config, "num_hidden_layers"):
            return int(sub_config.num_hidden_layers)
    if hasattr(config, "num_hidden_layers"):
        return int(config.num_hidden_layers)
    raise DemoError("无法从模型配置中确定语言层数，无法构建显式多卡分片。")


def flash_attn_is_installed() -> bool:
    return importlib.util.find_spec("flash_attn") is not None


def compute_layer_quotas(num_layers: int, gpu_count: int) -> List[int]:
    if gpu_count < 2:
        raise DemoError("构建多卡分片至少需要 2 张 GPU。")

    virtual_gpu_count = (gpu_count - 1) + FIRST_GPU_LAYER_FRACTION
    base_quota = math.ceil(num_layers / virtual_gpu_count)
    quotas = [base_quota] * gpu_count
    quotas[0] = max(1, math.ceil(base_quota * FIRST_GPU_LAYER_FRACTION))

    overflow = sum(quotas) - num_layers
    while overflow > 0:
        for index in range(gpu_count - 1, -1, -1):
            if overflow == 0:
                break
            if quotas[index] > 0:
                quotas[index] -= 1
                overflow -= 1

    if sum(quotas) < num_layers:
        quotas[-1] += num_layers - sum(quotas)

    return quotas


def build_device_map(num_layers: int, selected_gpus: Sequence[int]) -> Dict[str, int]:
    quotas = compute_layer_quotas(num_layers, len(selected_gpus))
    device_map: Dict[str, int] = {}
    layer_index = 0

    for gpu_id, quota in zip(selected_gpus, quotas):
        for _ in range(quota):
            device_map[f"language_model.model.layers.{layer_index}"] = gpu_id
            layer_index += 1

    first_gpu = selected_gpus[0]
    last_gpu = selected_gpus[-1]
    device_map["vision_model"] = first_gpu
    device_map["mlp1"] = first_gpu
    device_map["language_model.model.embed_tokens"] = first_gpu
    device_map["language_model.model.rotary_emb"] = first_gpu
    device_map["language_model.model.norm"] = last_gpu
    device_map["language_model.lm_head"] = last_gpu
    return device_map


def load_model_and_tokenizer(model_path: str, selected_gpus: Sequence[int]):
    try:
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer
    except ImportError as exc:
        raise DemoError(
            "缺少 `transformers` 或 `torch` 依赖。请先进入 README 里的独立推理环境。"
        ) from exc

    try:
        patch_timm_compat()
        config = AutoConfig.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        num_layers = get_num_hidden_layers(config)
        device_map = build_device_map(num_layers, selected_gpus)
        max_memory = {
            gpu_id: f"{REQUIRED_FREE_GIB_PER_GPU}GiB" for gpu_id in selected_gpus
        }
        use_flash_attn = flash_attn_is_installed()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model = AutoModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map=device_map,
            max_memory=max_memory,
            local_files_only=True,
            use_flash_attn=use_flash_attn,
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
            local_files_only=True,
        )
    except RuntimeError as exc:
        detail = str(exc)
        if "out of memory" in detail.lower():
            raise DemoError(
                "模型加载失败：出现 CUDA OOM。请先确认 `flash-attn` 已安装，再把 `--max-tiles` 调低并继续调整设备分片；"
                "如果仍然失败，再考虑扩到 5-6 张卡。代码不会自动切到 8-bit/4-bit。"
            ) from exc
        raise DemoError(f"模型加载失败：{detail}") from exc
    except OSError as exc:
        raise DemoError(f"无法从本地目录加载模型：{exc}") from exc

    return model, tokenizer


def run_inference(args: argparse.Namespace, estimate: Dict[str, Any]) -> Dict[str, Any]:
    validate_model_path(args.model_path)
    selected_gpus = estimate["requested_gpus"]
    model, tokenizer = load_model_and_tokenizer(args.model_path, selected_gpus)
    pixel_values = load_image_tensor(
        args.image,
        input_size=INPUT_SIZE,
        max_tiles=args.max_tiles,
        target_gpu=selected_gpus[0],
    )
    question = f"<image>\n{PROMPT}"
    generation_config = {
        "do_sample": False,
        "max_new_tokens": args.max_new_tokens,
    }

    try:
        response = model.chat(
            tokenizer,
            pixel_values,
            question,
            generation_config,
            history=None,
            return_history=True,
        )
    except RuntimeError as exc:
        detail = str(exc)
        if "out of memory" in detail.lower():
            raise DemoError(
                "推理失败：出现 CUDA OOM。请先把 `--max-tiles` 调低，再调整设备分片；"
                "如果仍然失败，再考虑扩到 5-6 张卡。代码不会自动切到 8-bit/4-bit。"
            ) from exc
        raise DemoError(f"推理失败：{detail}") from exc

    text = response[0] if isinstance(response, tuple) else response
    if not isinstance(text, str) or not text.strip():
        raise DemoError("模型返回了空响应。")

    return build_envelope(estimate=estimate, text=text.strip())


def build_envelope(*, estimate: Dict[str, Any], text: str | None) -> Dict[str, Any]:
    return {
        "backend": BACKEND,
        "model": MODEL_ID,
        "gpus": estimate["requested_gpus"],
        "dtype": DTYPE_NAME,
        "estimate": estimate,
        "prompt": PROMPT,
        "text": text,
    }


def main() -> int:
    args = build_parser().parse_args()

    try:
        requested_gpus = parse_requested_gpus(args.gpus)
        inventory = query_gpu_inventory()
        estimate = validate_environment(requested_gpus, inventory)

        if args.estimate_only:
            envelope = build_envelope(estimate=estimate, text=None)
            if args.json:
                print(json.dumps(envelope, indent=2, ensure_ascii=False))
            else:
                print("Preflight passed.")
            return 0

        envelope = run_inference(args, estimate)
    except DemoError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130

    if args.json:
        print(json.dumps(envelope, indent=2, ensure_ascii=False))
    else:
        print(envelope["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
