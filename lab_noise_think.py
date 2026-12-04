"""观察图片噪声变化时，本地视觉模型的猫狗分类结果。"""
import base64
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).parent
MODEL = "qwen3-vl:2b"                  # thinking 版本；instruct 版本不支持 think
OLLAMA_URL = "http://localhost:11434/api/chat"
NOISE_LEVELS = [0, 20, 40, 60]         # 0 是原图基线，其余三档由弱到强
LABELS = {"cat": "猫", "dog": "狗"}

# 你的图片放在脚本同目录下即可；也可以改成绝对路径
PHOTO_FILES = {
    "cat": ["cat.png"],
    "dog": ["dog.png"],
}
EXAMPLE_IMAGES = HERE

NOISE_OUTPUT = HERE / "output" / "noise_examples"
NUM_PREDICT = 1024                     # 给 thinking + 最终答案留足空间


def make_noisy_image(path, sigma, seed):
    """读取图片，叠加 N(0, sigma2) 高斯噪声，裁剪到 0~255 并保存。"""
    image = Image.open(path).convert("RGB")
    # 统一限制边长，减少上传体积和视觉编码时间
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    original = np.asarray(image, dtype=np.uint8)
    pixels = original.astype(np.float32)

    if sigma:
        rng = np.random.default_rng(seed)   # 固定种子，保证同一张图可复现
        pixels = np.clip(pixels + rng.normal(0, sigma, pixels.shape), 0, 255).astype(np.uint8)
    else:
        pixels = original.copy()

    image = Image.fromarray(pixels)
    changed = np.any(pixels != original, axis=2)
    mean_diff = np.abs(pixels.astype(np.int16) - original.astype(np.int16)).mean()

    saved_path = NOISE_OUTPUT / f"{path.stem}_sigma_{sigma}.png"
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(saved_path)

    stats = {
        "changed_percent": changed.mean() * 100,
        "mean_diff": mean_diff,
        "saved_path": saved_path,
    }
    return image, stats


def encode_image(image):
    """Ollama 图片接口接收 Base64 编码的 PNG。"""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def call_ollama(body, show_thinking=False):
    """流式读取 Ollama 回复；thinking 文字可实时显示，正文留给调用方解析。"""
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    thinking_parts, content_parts = [], []
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            for line in response:
                if not line.strip():
                    continue
                chunk = json.loads(line.decode("utf-8"))
                message = chunk.get("message", {})
                thinking = message.get("thinking", "")
                content = message.get("content", "")
                if thinking:
                    thinking_parts.append(thinking)
                    if show_thinking:
                        print(thinking, end="", flush=True)
                if content:
                    content_parts.append(content)
                if chunk.get("done"):
                    break
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Ollama 返回 HTTP {error.code}: {detail}") from error
    return "".join(thinking_parts), "".join(content_parts).strip()


def extract_label(content):
    """兼容纯文本标签和 JSON 标签。"""
    content = content.strip()
    try:
        content = json.loads(content).get("label", content)
    except (json.JSONDecodeError, AttributeError):
        pass
    label = str(content).strip(' \t\r\n"“”。，.!')
    return label if label in LABELS.values() else None


def classify(path, sigma, seed):
    """对单张图片在给定噪声等级下进行分类，返回 (标签, 噪声统计)。"""
    image, noise_stats = make_noisy_image(path, sigma, seed)
    encoded_image = encode_image(image)

    body = {
        "model": MODEL,
        "think": "low",        # 低思考档：保留思考文本，减少思考过长而没有答案
        "stream": True,
        "options": {"temperature": 0, "seed": 42, "num_predict": NUM_PREDICT},
        "messages": [{
            "role": "user",
            "content": (
                '快速判断图片属于猫还是狗。思考文字只写一句简短依据，'
                '不要列举可能性或反复推翻判断；最终答案只输出“猫”或“狗”其中一个词。'
            ),
            "images": [encoded_image],
        }],
    }

    print("  模型思考过程：", flush=True)
    fallback_content = fallback_thinking = ""   # 预置，避免后面引用未定义变量
    try:
        thinking, content = call_ollama(body, show_thinking=True)
    finally:
        print()
    if not thinking:
        print("  （模型没有返回 thinking 文本）")

    label = extract_label(content)
    if not label:
        # 兜底：同一 Thinking 模型，改用 JSON 格式再问一次
        print("  Thinking 请求未解析出类别，正在用同一模型重新请求…", flush=True)
        fallback = {
            "model": MODEL,
            "stream": True,
            "format": {
                "type": "object",
                "properties": {"label": {"type": "string", "enum": ["猫", "狗"]}},
                "required": ["label"],
            },
            "options": {"temperature": 0, "seed": 42, "num_predict": 256},
            "messages": [{
                "role": "user",
                "content": "判断图片是猫还是狗，只返回标签。",
                "images": [encoded_image],
            }],
        }
        fallback_thinking, fallback_content = call_ollama(fallback, show_thinking=True)
        print()
        label = extract_label(fallback_content)

    if not label:
        detail = fallback_content or fallback_thinking
        raise RuntimeError(
            "兜底请求仍未返回有效的猫狗标签。"
            + (f"模型输出片段：{detail[-500:]}" if detail else "模型没有返回正文或思考文本。")
        )

    print(f"  最终答案：{label}")
    return label, noise_stats


def main():
    files = [
        (EXAMPLE_IMAGES/ filename, LABELS[category])
        for category, filenames in PHOTO_FILES.items()
        for filename in filenames
    ]
    missing = [str(path) for path, _ in files if not path.exists()]
    if missing:
        raise SystemExit("找不到猫狗照片：\n" + "\n".join(missing) + "\n请把图片放在脚本同目录，或修改 PHOTO_FILES。")

    baseline = {}      # 每张图在原图基线下的预测
    first_flip = {}    # 每张图首次发生翻转的 sigma
    total = len(files)

    print(
        f"模型：{MODEL} | 图片：{total} 张 | 噪声档位：{NOISE_LEVELS} "
        f"| 最多 {total * len(NOISE_LEVELS)} 次调用"
    )
    print("只改变输入图片的噪声；模型、提示词和采样设置保持不变。\n")

    for sigma in NOISE_LEVELS:
        correct = flips = 0
        condition = "原图基线" if sigma == 0 else f"加噪实验（sigma={sigma}）"
        print(f"\n{'=' * 12} {condition} {'=' * 12}")

        for position, (path, answer) in enumerate(files, start=1):
            print(f"\n图片 {position}/{total}：{path.name} | sigma={sigma}")
            print("  正在读取图片并请求本地模型…", flush=True)
            started = time.perf_counter()
            # 同一张图在各 sigma 下复用同一个种子，保证噪声强度比较公平
            prediction, noise_stats = classify(path, sigma, seed=100 + position)
            elapsed = time.perf_counter() - started

            correct += prediction == answer
            if sigma == 0:
                baseline[path] = prediction
                flip_note = "原图基线"
            else:
                flipped = prediction != baseline[path]
                flips += flipped
                flip_note = f"发生翻转：{baseline[path]}→{prediction}" if flipped else "未翻转"
                if flipped and path not in first_flip:
                    first_flip[path] = sigma

            is_correct = prediction == answer
            result_mark = "正确" if is_correct else "错误"
            print(f"  判断结果：{result_mark} | 预测={prediction} | 真实标签={answer}")
            print(f"  与原图比较：{flip_note} | 耗时={elapsed:.1f}s")
            print(
                f"  噪声变化：{noise_stats['changed_percent']:.1f}% 像素改变，"
                f"RGB 平均变化={noise_stats['mean_diff']:.2f}/255"
            )
            print(f"  加噪图片：{noise_stats['saved_path']}")

        print(f"\n本档结果：准确率 {correct / total:.0%} | 相对原图翻转率 {flips / total:.0%}")

    print("\n========== 首次预测翻转 ==========")
    for path, _ in files:
        if path in first_flip:
            print(f"{path.name}：sigma={first_flip[path]}")
        else:
            print(f"{path.name}：本次噪声等级内没有翻转")


if __name__ == "__main__":
    main()