#!/usr/bin/env python3
"""
CLI to extract all values under keys named "displayURL" (case-insensitive)
from a JSON payload and download the referenced images concurrently.

Features:
- Accepts input JSON from a file path, URL, or stdin
- Recursively finds keys named displayURL (case-insensitive)
- Concurrent downloads with retry and timeout controls
- Validates Content-Type and only saves if it's an image (unless forced)
- Safe, de-duplicated filenames with collision handling
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, List, Optional, Set

import aiohttp


ILLEGAL_FILENAME_CHARS = r"<>:\\\"/\\|\?\*"  # Windows-incompatible characters
ILLEGAL_FILENAME_PATTERN = re.compile(f"[{ILLEGAL_FILENAME_CHARS}]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="download-display-urls",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(
            """
            Extract image URLs from keys named 'displayURL' (case-insensitive) in a JSON and download them.

            Examples:
              - From a local file:
                download-display-urls --input data.json --out images/

              - From a remote JSON URL:
                download-display-urls --json-url https://example.com/data.json --out images/

              - From stdin:
                type data.json | download-display-urls --stdin --out images/
            """
        ),
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input", type=str, help="Path to local JSON file")
    input_group.add_argument("--json-url", type=str, help="URL to fetch JSON from")
    input_group.add_argument("--stdin", action="store_true", help="Read JSON from stdin")

    parser.add_argument("--out", type=str, default="downloads", help="Output directory for images")
    parser.add_argument("--concurrency", type=int, default=10, help="Max concurrent downloads")
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-request timeout seconds")
    parser.add_argument("--retries", type=int, default=2, help="Number of retry attempts on failure")
    parser.add_argument(
        "--max",
        type=int,
        default=None,
        dest="max_items",
        help="Maximum number of images to download (after de-duplication)",
    )
    parser.add_argument(
        "--allow-non-image",
        action="store_true",
        help="Save even if Content-Type is not image/*",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not download; just print detected URLs",
    )

    return parser.parse_args()


def load_json_from_file(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json_from_stdin() -> Any:
    data = sys.stdin.read()
    text = (data or "").strip()

    if not text:
        raise RuntimeError(
            "No input received on stdin. Copy the JSON first (Ctrl+A, Ctrl+C) or pipe a file."
        )

    # Allow pasting Markdown-fenced JSON like ```json ... ```
    if text.startswith("```"):
        # Remove opening fence with optional language tag
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1 :]
        # Remove trailing fence if present
        if text.endswith("```"):
            text = text[: -3]
        text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        snippet = text[:200].replace("\n", " ")
        raise RuntimeError(
            f"Invalid JSON from stdin: {exc.msg} at pos {exc.pos}. "
            f"Ensure you pasted raw JSON (no markdown fences). Snippet: {snippet}"
        ) from exc


def load_json_from_url(url: str, timeout: float) -> Any:
    # Avoid adding a sync HTTP dependency; use stdlib
    from urllib.request import urlopen
    from urllib.error import URLError

    try:
        with urlopen(url, timeout=timeout) as resp:
            charset = resp.headers.get_content_charset() or "utf-8"
            data = resp.read().decode(charset, errors="replace")
            return json.loads(data)
    except URLError as exc:
        raise RuntimeError(f"Failed to fetch JSON from URL: {url} ({exc})")


def iter_display_urls(obj: Any) -> Iterable[str]:
    """Yield all string values under keys named 'displayURL' (case-insensitive)."""
    stack = [obj]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            for key, value in current.items():
                if isinstance(key, str) and key.lower() == "displayurl":
                    # value can be a string or a list of strings
                    if isinstance(value, str):
                        yield value
                    elif isinstance(value, list):
                        for item in value:
                            if isinstance(item, str):
                                yield item
                    # if value is a dict or other types, we ignore; spec implies URL(s)
                # continue traversal
                stack.append(value)
        elif isinstance(current, list):
            stack.extend(current)
        # primitives are ignored


def is_http_url(url: str) -> bool:
    return url.startswith("http://") or url.startswith("https://")


def sanitize_filename(name: str) -> str:
    # Remove disallowed characters and collapse whitespace
    cleaned = ILLEGAL_FILENAME_PATTERN.sub("_", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Avoid empty filenames
    return cleaned or "file"


def choose_filename(url: str, content_type: Optional[str], output_dir: Path, used_names: Set[str]) -> Path:
    from urllib.parse import urlparse, unquote

    parsed = urlparse(url)
    basename = sanitize_filename(unquote(Path(parsed.path).name))

    # If URL has no basename, create one
    if not basename:
        basename = "image"

    # Add extension if missing and we have a usable content-type
    if "." not in basename and content_type:
        ext = guess_extension_from_content_type(content_type)
        if ext:
            basename = f"{basename}{ext}"

    # Ensure uniqueness
    candidate = basename
    index = 1
    while candidate.lower() in used_names or (output_dir / candidate).exists():
        stem = Path(basename).stem
        suffix = Path(basename).suffix
        candidate = f"{stem}_{index}{suffix}"
        index += 1

    used_names.add(candidate.lower())
    return output_dir / candidate


def guess_extension_from_content_type(content_type: str) -> str:
    mapping = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/gif": ".gif",
        "image/webp": ".webp",
        "image/bmp": ".bmp",
        "image/tiff": ".tiff",
        "image/svg+xml": ".svg",
        "image/heic": ".heic",
        "image/avif": ".avif",
    }
    normalized = content_type.split(";")[0].strip().lower()
    return mapping.get(normalized, "")


async def fetch_and_save(
    session: aiohttp.ClientSession,
    url: str,
    output_dir: Path,
    allow_non_image: bool,
    timeout_s: float,
    retries: int,
    used_names: Set[str],
) -> Optional[Path]:
    attempt = 0
    while True:
        attempt += 1
        try:
            timeout = aiohttp.ClientTimeout(total=timeout_s)
            async with session.get(url, timeout=timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}")

                content_type = resp.headers.get("Content-Type", "")
                if not allow_non_image and not content_type.lower().startswith("image/"):
                    raise RuntimeError(f"Non-image Content-Type: {content_type or 'unknown'}")

                data = await resp.read()
                output_dir.mkdir(parents=True, exist_ok=True)
                out_path = choose_filename(url, content_type, output_dir, used_names)
                with open(out_path, "wb") as f:
                    f.write(data)
                return out_path
        except Exception as exc:  # noqa: BLE001 - surfacing any issue succinctly
            if attempt > (retries + 1):
                print(f"Failed: {url} ({exc})", file=sys.stderr)
                return None
            await asyncio.sleep(min(2 ** (attempt - 1), 5))


async def download_all(
    urls: List[str],
    output_dir: Path,
    concurrency: int,
    allow_non_image: bool,
    timeout_s: float,
    retries: int,
) -> List[Path]:
    connector = aiohttp.TCPConnector(limit_per_host=concurrency, ssl=False)
    headers = {
        "User-Agent": "download-display-urls/1.0 (+https://example.com)",
        "Accept": "image/*, */*;q=0.8",
    }
    used_names: Set[str] = set()

    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        semaphore = asyncio.Semaphore(concurrency)
        results: List[Optional[Path]] = []

        async def bound_fetch(url: str) -> Optional[Path]:
            async with semaphore:
                return await fetch_and_save(
                    session=session,
                    url=url,
                    output_dir=output_dir,
                    allow_non_image=allow_non_image,
                    timeout_s=timeout_s,
                    retries=retries,
                    used_names=used_names,
                )

        tasks = [asyncio.create_task(bound_fetch(u)) for u in urls]
        for coro in asyncio.as_completed(tasks):
            results.append(await coro)

    return [p for p in results if p is not None]


def main() -> None:
    args = parse_args()

    # Load JSON
    if args.input:
        payload = load_json_from_file(args.input)
    elif args.json_url:
        payload = load_json_from_url(args.json_url, timeout=args.timeout)
    else:
        payload = load_json_from_stdin()

    # Extract URLs
    raw_urls = list(iter_display_urls(payload))
    http_urls = [u for u in raw_urls if isinstance(u, str) and is_http_url(u.strip())]

    # De-duplicate while preserving order
    deduped: List[str] = list(dict.fromkeys([u.strip() for u in http_urls]))
    if args.max_items is not None:
        deduped = deduped[: args.max_items]

    if args.dry_run:
        print("Detected displayURL values (deduped):")
        for u in deduped:
            print(u)
        print(f"Total: {len(deduped)}")
        return

    if not deduped:
        print("No valid displayURL image URLs found.")
        return

    output_dir = Path(args.out)
    print(f"Downloading {len(deduped)} images to '{output_dir}'...")

    saved_paths = asyncio.run(
        download_all(
            urls=deduped,
            output_dir=output_dir,
            concurrency=args.concurrency,
            allow_non_image=args.allow_non_image,
            timeout_s=args.timeout,
            retries=args.retries,
        )
    )

    print(f"Saved {len(saved_paths)} files to '{output_dir}'.")


if __name__ == "__main__":
    main()


