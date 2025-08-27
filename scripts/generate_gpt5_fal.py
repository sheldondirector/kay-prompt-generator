#!/usr/bin/env python3
"""
Sequential pipeline:
1) For each image in --images-dir, build a data URL and send to GPT‑5 (Responses API)
   to extract the middle portion of a long-form lifestyle fashion prompt.
2) Combine with fixed Globals prefix/suffix to form the full prompt.
3) Immediately call FAL (fal-ai/qwen-image) with LoRA and specified params.
4) Save results into --output-dir and append a CSV ledger.

Environment variables (via .env):
- OPENAI_API_KEY
- FAL_KEY
"""

from __future__ import annotations

import argparse
import base64
import csv
import os
import time
import random
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import requests
from dotenv import load_dotenv

# OpenAI SDK (v1+)
from openai import OpenAI

# FAL client
import fal_client


# ------------------------------
# Configuration constants
# ------------------------------

SYSTEM_INSTRUCTIONS = (
    "You are an expert fashion photography prompt writer."
    " Study the provided image carefully and produce only the middle segment"
    " of a single-paragraph generative photography prompt focusing on wardrobe,"
    " pose/gesture, camera framing, environment/setting, scene details, and lighting."
    " Do not include the fixed subject sentence or the fixed style sentence;"
    " I will add those prefix/suffix parts externally."
    " Your text must be natural, specific, and vivid, with concrete nouns and adjectives."
    " Your prompt MUST be SFW and avoid any censorship issues"
    " Avoid repeating global subject descriptors (face traits, name) and avoid any artist attributions."
)

USER_TASK_TEMPLATE = (
    "From this image, extract a detailed, single paragraph that describes wardrobe,"
    " pose and body language, camera framing, environment, composition, and lighting."
    " Use neutral, grounded language. No lists, no headings."
)

GLOBAL_PREFIX = (
    "Lifestyle fashion photograph of a beautiful chinese woman named Kayan,"
    " almond eyes, oval face, small nose. "
)

GLOBAL_SUFFIX = (
    " The style is reminiscent of a modern fashion magazine, conveying a relaxed"
    " and casual elegance. The photo has a high level of detail and a naturalistic"
    " color profile, as if shot on a Fujifilm GFX 100S."
)

NEGATIVE_PROMPT_DEFAULT = (
    "ugly, distorted, blurry, fat face, bad anatomy, bad hands, text, logos"
)


# ------------------------------
# Data classes
# ------------------------------

@dataclass
class FalConfig:
    width: int = 1120
    height: int = 1440
    steps: int = 30
    guidance: float = 2.5
    num_images: int = 4
    enable_safety: bool = True
    output_format: str = "png"
    acceleration: str = "regular"  # none | regular | high
    loras: List[Dict[str, object]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.loras is None:
            self.loras = [
                {
                    "path": "https://huggingface.co/sheldondirector/kayqwen5500/blob/main/kayan_000005500.safetensors",
                    "scale": 1.03,
                }
            ]


# ------------------------------
# Utilities
# ------------------------------

def b64_data_url_for_image(path: Path) -> str:
    with path.open("rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        mime = "image/jpeg"
    elif ext == ".png":
        mime = "image/png"
    else:
        mime = "image/jpeg"
    return f"data:{mime};base64,{b64}"


def iter_images(images_dir: Path) -> Iterable[Path]:
    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            yield p


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# ------------------------------
# OpenAI: Responses API wrapper
# ------------------------------

_REQUEST_TIMEOUT_S = 60.0


def _uses_responses_api(model: str) -> bool:
    return model.lower().startswith("gpt-5")


def _make_responses_kwargs(model: str, data_url: str, max_tokens: int, temperature: float) -> Dict[str, object]:
    return {
        "model": model,
        "max_output_tokens": max_tokens,
        "input": [
            {
                "role": "system",
                "content": [{"type": "input_text", "text": SYSTEM_INSTRUCTIONS}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": USER_TASK_TEMPLATE},
                    {"type": "input_image", "image_url": data_url},
                ],
            },
        ],
        "temperature": temperature,
    }


def _extract_text(resp) -> str:
    text = (getattr(resp, "output_text", "") or "").strip()
    if text:
        return text
    try:
        parts: List[str] = []
        for item in getattr(resp, "output", []) or []:
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", None) in ("output_text", "text"):
                    parts.append(getattr(c, "text", ""))
        return " ".join(p for p in parts if p).strip()
    except Exception:
        return ""


def _chat_completion_on_image(client: OpenAI, data_url: str, max_tokens: int, chat_model: str = "gpt-4o") -> str:
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
        {"role": "user", "content": [
            {"type": "text", "text": USER_TASK_TEMPLATE},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]},
    ]
    resp = client.chat.completions.create(
        model=chat_model,
        messages=messages,
        max_completion_tokens=max_tokens,
        timeout=_REQUEST_TIMEOUT_S,
    )
    text = (resp.choices[0].message.content or "").strip()
    return " ".join(text.split())


def caption_with_gpt5(client: OpenAI, model: str, img_path: Path, temperature: float, max_tokens: int) -> str:
    data_url = b64_data_url_for_image(img_path)
    if _uses_responses_api(model):
        kwargs = _make_responses_kwargs(model=model, data_url=data_url, max_tokens=max_tokens, temperature=temperature)
        try:
            resp = client.responses.create(timeout=_REQUEST_TIMEOUT_S, **kwargs)
            middle = _extract_text(resp)
            middle = " ".join(middle.split())
            if middle:
                return middle
        except Exception as exc:  # noqa: BLE001
            # Fall back to chat completions automatically
            return _chat_completion_on_image(client, data_url, max_tokens, chat_model="gpt-4o")
        # If empty output, fallback to chat
        return _chat_completion_on_image(client, data_url, max_tokens, chat_model="gpt-4o")
    else:
        # Directly use chat completions path
        return _chat_completion_on_image(client, data_url, max_tokens, chat_model=model)


def build_final_prompt(middle: str) -> str:
    return f"{GLOBAL_PREFIX}{middle}{GLOBAL_SUFFIX}"


# ------------------------------
# FAL client wrapper
# ------------------------------

def call_fal_qwen_image(prompt: str, negative_prompt: str, cfg: FalConfig, seed: Optional[int]) -> Dict[str, object]:
    arguments = {
        "prompt": prompt,
        "image_size": {"width": cfg.width, "height": cfg.height},
        "num_inference_steps": cfg.steps,
        "guidance_scale": cfg.guidance,
        "num_images": cfg.num_images,
        "enable_safety_checker": cfg.enable_safety,
        "output_format": cfg.output_format,
        "negative_prompt": negative_prompt,
        "acceleration": cfg.acceleration,
        "loras": cfg.loras,
    }
    if seed is not None:
        arguments["seed"] = int(seed)

    def _on_update(update):
        if isinstance(update, fal_client.InProgress):
            for log in update.logs:
                msg = log.get("message")
                if msg:
                    print(msg)

    result = fal_client.subscribe("fal-ai/qwen-image", arguments=arguments, with_logs=True, on_queue_update=_on_update)
    return result  # dict-like


def download_image(url: str, out_path: Path) -> None:
    r = requests.get(url, timeout=90)
    r.raise_for_status()
    ensure_dir(out_path.parent)
    with out_path.open("wb") as f:
        f.write(r.content)


# ------------------------------
# Main pipeline
# ------------------------------

def get_full_model_list(client: OpenAI) -> List[str]:
    try:
        resp = client.models.list()
        return sorted([m.id for m in getattr(resp, "data", []) if isinstance(getattr(m, "id", None), str)])
    except Exception:
        return []


def choose_model_interactive(client: OpenAI) -> str:
    model_ids = get_full_model_list(client)
    if not model_ids:
        print("No models available from API.", file=sys.stderr)
        sys.exit(2)
    print("\nAvailable OpenAI models:")
    for idx, mid in enumerate(model_ids, 1):
        print(f"  {idx}. {mid}")
    while True:
        try:
            choice = int(input("\nEnter the number of the model to use: "))
            if 1 <= choice <= len(model_ids):
                return model_ids[choice - 1]
        except Exception:
            pass
        print(f"Please enter a number between 1 and {len(model_ids)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate prompts with GPT‑5 and images with FAL, sequentially per input image.",
    )
    parser.add_argument("--images-dir", type=str, default="Images", help="Folder containing input images (jpg, jpeg, png)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.getenv("OUTPUT_DIR", r"D:\\FLUX_TOOLS\\final_images\\SELECTS"),
        help="Folder to save outputs and ledger.csv",
    )
    parser.add_argument("--openai-model", type=str, default="choose", help="Model id or 'choose' to pick interactively")
    parser.add_argument("--temperature", type=float, default=0.2, help="Temperature for GPT prompt generation")
    parser.add_argument("--max-tokens", type=int, default=500, help="Max output tokens for GPT prompt generation")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of images to process (0 = all)")
    parser.add_argument("--sleep", type=float, default=5.0, help="Seconds to wait after each FAL call and between images")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set. Create a .env with OPENAI_API_KEY=")
    if not os.getenv("FAL_KEY"):
        raise SystemExit("FAL_KEY not set. Create a .env with FAL_KEY=")

    args = parse_args()
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    ledger_path = output_dir / "ledger.csv"

    # Prepare clients
    openai_client = OpenAI()

    # Choose model interactively if requested
    model_arg = (args.openai_model or "").strip()
    if model_arg.lower() == "choose":
        primary_model = choose_model_interactive(openai_client)
    else:
        primary_model = model_arg

    fal_cfg = FalConfig()

    processed = 0
    for img_path in iter_images(images_dir):
        if args.limit and processed >= args.limit:
            break
        print(f"Processing {img_path.name} ...")

        # 1) Extract middle segment via GPT‑5
        try:
            middle = caption_with_gpt5(
                client=openai_client,
                model=primary_model,
                img_path=img_path,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            middle = (middle or "").strip()
            if not middle:
                print(f"Prompt extraction returned empty/blocked for {img_path.name}. Skipping.")
                if args.sleep > 0:
                    time.sleep(args.sleep)
                continue
        except Exception as exc:
            print(f"Prompt extraction failed for {img_path.name}: {exc}. Skipping.")
            if args.sleep > 0:
                time.sleep(args.sleep)
            continue

        # 2) Build final prompt
        full_prompt = build_final_prompt(middle)

        # 3) Call FAL
        seed = random.randint(1, 2**31 - 1)
        try:
            result = call_fal_qwen_image(
                prompt=full_prompt,
                negative_prompt=NEGATIVE_PROMPT_DEFAULT,
                cfg=fal_cfg,
                seed=seed,
            )
        except Exception as exc:
            print(f"FAL generation failed for {img_path.name}: {exc}. Skipping.")
            if args.sleep > 0:
                time.sleep(args.sleep)
            continue

        # Give the CDN time to publish artifacts
        if args.sleep > 0:
            time.sleep(args.sleep)

        # 4) Save image(s) and append ledger
        images = result.get("images") or []
        if not images:
            print(f"No images returned for {img_path.name} (possibly rejected). Skipping.")
            if args.sleep > 0:
                time.sleep(args.sleep)
            continue
        timings = result.get("timings") or {}
        req_prompt = result.get("prompt") or full_prompt

        row_written = False
        for idx, item in enumerate(images):
            url = item.get("url")
            if not url:
                continue
            width = item.get("width")
            height = item.get("height")
            out_name = f"{img_path.stem}__seed{seed:010d}__{idx+1}.png"
            out_path = output_dir / out_name
            try:
                download_image(url, out_path)
            except Exception as exc:  # noqa: BLE001
                print(f"Failed to download generated image: {exc}")
                continue

            # Append ledger
            with ledger_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not row_written and ledger_path.stat().st_size == 0:
                    writer.writerow([
                        "source_image",
                        "prompt",
                        "negative_prompt",
                        "seed",
                        "image_url",
                        "width",
                        "height",
                        "timings_ms",
                    ])
                writer.writerow([
                    str(img_path),
                    req_prompt,
                    NEGATIVE_PROMPT_DEFAULT,
                    seed,
                    url,
                    width,
                    height,
                    int(timings.get("inference", 0)) if isinstance(timings, dict) else "",
                ])
                row_written = True

        processed += 1
        print(f"Done: {img_path.name}")
        if args.sleep > 0:
            time.sleep(args.sleep)

    print(f"Completed {processed} image(s). Outputs: {output_dir}")


if __name__ == "__main__":
    main()


