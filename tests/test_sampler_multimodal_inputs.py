from __future__ import annotations

import base64
from pathlib import Path

import pytest

from pdesr.evolution import (
    build_sampler_message_content,
    image_input_to_content_block,
    normalize_sampler_image_inputs,
    summarize_sampler_image_inputs,
)


def test_sampler_message_content_is_text_only_without_images() -> None:
    assert build_sampler_message_content("prompt text") == [
        {"type": "text", "text": "prompt text"}
    ]


def test_explicit_empty_image_blocks_still_send_text_only() -> None:
    assert build_sampler_message_content("prompt text", image_content_blocks=[]) == [
        {"type": "text", "text": "prompt text"}
    ]


def test_static_image_blocks_are_preserved_without_implicit_feedback() -> None:
    image_block = {
        "type": "image_url",
        "image_url": {"url": "https://example.test/static-observed-u.png"},
    }

    assert build_sampler_message_content(
        "prompt text",
        image_content_blocks=[image_block],
    ) == [
        {"type": "text", "text": "prompt text"},
        image_block,
    ]


def test_local_sampler_image_is_encoded_as_data_url(tmp_path: Path) -> None:
    image_bytes = b"\x89PNG\r\n\x1a\nfake-png-body"
    image_path = tmp_path / "observable_trace.png"
    image_path.write_bytes(image_bytes)

    content = build_sampler_message_content("prompt text", [str(image_path)])

    assert content[0] == {"type": "text", "text": "prompt text"}
    image_url = content[1]["image_url"]["url"]
    assert content[1]["type"] == "image_url"
    assert image_url.startswith("data:image/png;base64,")
    payload = image_url.split(",", 1)[1]
    assert base64.b64decode(payload) == image_bytes

    summary = summarize_sampler_image_inputs([str(image_path)])
    assert summary == [
        {
            "source": "file",
            "path": str(image_path),
            "mime_type": "image/png",
            "bytes": len(image_bytes),
        }
    ]


def test_url_sampler_image_is_passed_without_fetching() -> None:
    block = image_input_to_content_block("https://example.test/plot.webp")

    assert block == {
        "type": "image_url",
        "image_url": {"url": "https://example.test/plot.webp"},
    }


def test_relative_sampler_image_paths_can_be_normalized(tmp_path: Path) -> None:
    normalized = normalize_sampler_image_inputs(
        ["plots/trace.png", "https://example.test/plot.png"],
        base_dir=tmp_path,
    )

    assert normalized == [
        str(tmp_path / "plots" / "trace.png"),
        "https://example.test/plot.png",
    ]


def test_unsupported_local_sampler_image_type_is_rejected(tmp_path: Path) -> None:
    image_path = tmp_path / "trace.svg"
    image_path.write_text("<svg />", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported sampler image type"):
        image_input_to_content_block(str(image_path))
