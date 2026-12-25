# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Integration tests for api.type image_generation (SGLang's /v1/images/generations).

Each test sends one request through the real client to a fake that answers with a fixed body, and checks
the recorded metric: which replies are images and which are failures, what is measured of each image, and
that no base64 or image URL is kept. No model server needed.
"""

import base64
import io
import json
import logging
import struct
import zlib
from typing import Dict, List, Optional
from unittest.mock import patch

import pytest
from PIL import Image as PILImage

from fake_truncating_server import TruncatingSSEServer
from openai_client_harness import generate_report_files, run_request_against

from inference_perf.apis import ImageGenerationAPIData, RequestLifecycleMetric
from inference_perf.client.modelserver import openai_client as openai_client_module
from inference_perf.client.modelserver.otel_instrumentation import OTelInstrumentation
from inference_perf.config import APIConfig, APIType


# (64, 32, "PNG") -> the bytes of a red 64x32 PNG.
def encode_image(width: int, height: int, image_format: str) -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (width, height), "red").save(buffer, image_format)
    return buffer.getvalue()


# The header of a 20000x20000 PNG with no pixel data: Pillow refuses to open an image that large.
def oversized_png() -> bytes:
    chunks = ((b"IHDR", struct.pack(">IIBBBBB", 20000, 20000, 8, 2, 0, 0, 0)), (b"IDAT", b""))
    return b"\x89PNG\r\n\x1a\n" + b"".join(
        struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body)) for name, body in chunks
    )


# b"abc" -> "YWJj", as a server puts it in b64_json.
def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


PNG = encode_image(64, 32, "PNG")
JPEG = encode_image(30, 40, "JPEG")
WEBP = encode_image(50, 50, "WEBP")
OVERSIZED = oversized_png()
SIGNED_URL = "https://storage.example/i.png?sig=SECRET"
GOOD_ENTRY = {"b64_json": b64(PNG), "url": SIGNED_URL}
PNG_SIZE = {"bytes": len(PNG), "pixels": 2048, "aspect_ratio": 2.0}


# One request with the 4-word prompt "a red paper boat" against a server that answers `status` with `body`, sent as JSON
# text unless it is a string already; missing_bytes above 0 drops the connection that many bytes early.
async def send(
    body: object, missing_bytes: int = 0, content_type: str = "application/json", status: int = 200
) -> RequestLifecycleMetric:
    text = body if isinstance(body, str) else json.dumps(body)
    async with TruncatingSSEServer(
        [], missing_bytes=missing_bytes, body=text, content_type=content_type, status=status
    ) as server:
        return await run_request_against(
            server.base_url, APIConfig(type=APIType.ImageGeneration), ImageGenerationAPIData(prompt="a red paper boat")
        )


# Prompt "a red paper boat" for model "m" -> model, prompt and response_format b64_json, and no text-generation fields.
async def test_request_body_asks_for_base64() -> None:
    body = await ImageGenerationAPIData(prompt="a red paper boat").to_request_body("m", 16, True, False)
    assert body == {"model": "m", "prompt": "a red paper boat", "response_format": "b64_json"}


# A PNG, a JPEG and a WebP of different sizes -> count 3 with each one's own bytes, pixels and aspect ratio. A
# 20000x20000 PNG -> its bytes, with pixels and aspect ratio not measured. Prompt tokens are the server's 9 when
# usage reports them, else the prompt's 4 words.
@pytest.mark.parametrize(
    "body, sizes, prompt_tokens",
    [
        ({"data": [GOOD_ENTRY]}, [PNG_SIZE], 4),
        (
            {"data": [{"b64_json": b64(data)} for data in (PNG, JPEG, WEBP)], "usage": {"prompt_tokens": 9}},
            [
                PNG_SIZE,
                {"bytes": len(JPEG), "pixels": 1200, "aspect_ratio": 0.75},
                {"bytes": len(WEBP), "pixels": 2500, "aspect_ratio": 1.0},
            ],
            9,
        ),
        (
            {"data": [{"b64_json": b64(OVERSIZED)}], "usage": None},
            [{"bytes": len(OVERSIZED), "pixels": None, "aspect_ratio": None}],
            4,
        ),
    ],
    ids=["one", "three_formats", "oversized"],
)
async def test_returned_images_are_measured(
    body: Dict[str, object], sizes: List[Dict[str, Optional[float]]], prompt_tokens: int
) -> None:
    metric = await send(body)

    assert metric.error is None
    assert metric.info.request_metrics.text.input_tokens == prompt_tokens
    response_metrics = metric.info.response_metrics
    assert response_metrics is not None and response_metrics.image is not None
    assert response_metrics.image.count == len(sizes)
    assert [
        {"bytes": i.bytes, "pixels": i.pixels, "aspect_ratio": i.aspect_ratio} for i in response_metrics.image.instances
    ] == sizes


# A 200 that holds no usable image, or a good image beside a bad one -> a failure naming the reason and the entry's
# position, with no response metrics, so nothing is reported as 0 images.
@pytest.mark.parametrize(
    "body, error_type, message",
    [
        ({"data": []}, "InvalidResponseError", "no images in data"),
        ({"id": "x"}, "InvalidResponseError", "no images in data"),
        ({"data": "x"}, "InvalidResponseError", "no images in data"),
        ([1], "InvalidResponseError", "no images in data"),
        ({"data": ["x"]}, "InvalidResponseError", "no b64_json in data[0]"),
        ({"data": [{"url": SIGNED_URL}]}, "InvalidResponseError", "no b64_json in data[0]"),
        ({"data": [GOOD_ENTRY, {"b64_json": None}]}, "InvalidResponseError", "no b64_json in data[1]"),
        ({"data": [{"b64_json": ""}]}, "InvalidResponseError", "no b64_json in data[0]"),
        ({"data": [{"b64_json": 7}]}, "InvalidResponseError", "no b64_json in data[0]"),
        ({"data": [GOOD_ENTRY, {"b64_json": "not base64!"}]}, "InvalidResponseError", "invalid base64 in data[1]"),
        ({"data": [{"b64_json": b64(b"text")}]}, "InvalidResponseError", "no readable image in data[0]"),
        ({"data": [{"b64_json": b64(PNG[:20])}]}, "InvalidResponseError", "no readable image in data[0]"),
        ({"error": {"message": "boom"}}, "InBandError", "200 response with an error payload"),
        ('{"data": [', "JSONDecodeError", "Expecting value"),
    ],
)
async def test_reply_without_usable_images_fails(body: object, error_type: str, message: str) -> None:
    metric = await send(body)

    assert metric.error is not None
    assert metric.error.error_type == error_type
    assert message in metric.error.error_msg
    assert metric.info.response_metrics is None


# A connection dropped mid-body, and a text/html reply instead of JSON -> failures with aiohttp's error type.
@pytest.mark.parametrize(
    "missing_bytes, content_type, error_type",
    [(64, "application/json", "ClientPayloadError"), (0, "text/html", "ContentTypeError")],
)
async def test_broken_reply_fails(missing_bytes: int, content_type: str, error_type: str) -> None:
    metric = await send({"data": [GOOD_ENTRY]}, missing_bytes, content_type)

    assert metric.error is not None
    assert metric.error.error_type == error_type
    assert metric.info.response_metrics is None


# usage holding a value that is no token count -> that value is missing, not 0 and not a crash: the report is written
# with the prompt's 4 words, both counts marked as client-side, and nothing cached.
@pytest.mark.parametrize(
    "usage",
    [
        [9],
        {"prompt_tokens": "9"},
        {"prompt_tokens": -2},
        {"prompt_tokens": True},
        {"prompt_tokens": 10**400},
        {"completion_tokens": "NaN"},
        {"prompt_tokens_details": [1]},
        {"prompt_tokens_details": {"cached_tokens": -3}},
        {"prompt_tokens_details": {"cached_tokens": 3}},
        {"prompt_tokens": "9", "prompt_tokens_details": {"cached_tokens": 8}},
    ],
    ids=[
        "list",
        "string",
        "negative",
        "bool",
        "huge",
        "nan",
        "details_list",
        "negative_cached",
        "cached_without_prompt",
        "cached_with_bad_prompt",
    ],
)
async def test_malformed_usage_is_missing(usage: object) -> None:
    metric = await send({"data": [GOOD_ENTRY], "usage": usage})

    summary = (await generate_report_files([metric]))["summary_lifecycle_metrics.json"].get_contents()
    assert summary["successes"]["count"] == 1
    assert summary["successes"]["prompt_tokens"]["total"] == 4
    assert summary["successes"]["prompt_tokens"]["cached"] == 0
    assert summary["successes"]["client_fallback_requests"] == {"prompt": 1, "output": 1}


# usage with 4 prompt tokens and 5 of them cached -> the cached count is missing, the prompt count is kept.
async def test_cached_tokens_above_prompt_tokens_are_missing() -> None:
    usage = {"prompt_tokens": 4, "prompt_tokens_details": {"cached_tokens": 5}}
    metric = await send({"data": [GOOD_ENTRY], "usage": usage})

    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.server_usage == {"prompt_tokens": 4}


# usage with 9 prompt tokens, 5 of them cached, and 0 output tokens -> kept as sent.
async def test_server_usage_is_kept() -> None:
    usage = {"prompt_tokens": 9, "completion_tokens": 0, "prompt_tokens_details": {"cached_tokens": 5}}
    metric = await send({"data": [GOOD_ENTRY], "usage": usage})

    assert metric.info.response_metrics is not None
    assert metric.info.response_metrics.server_usage == usage


# Replies holding a base64 image and a signed URL in data, in an error, in unknown fields or in a body that is not a
# JSON object -> neither is in the kept body, the error, the span, the log or any report. The error is a fixed reason.
@pytest.mark.parametrize(
    "status, body, error_msg",
    [
        (200, {"data": [GOOD_ENTRY], "text": SIGNED_URL, "images": [GOOD_ENTRY]}, None),
        (200, {"data": [GOOD_ENTRY, {"b64_json": "!"}]}, "200 response with invalid base64 in data[1].b64_json"),
        (200, {"error": {"message": SIGNED_URL}, "data": [GOOD_ENTRY]}, "200 response with an error payload"),
        (200, json.dumps({"data": [GOOD_ENTRY]})[:-1], "Expecting ',' delimiter"),
        (200, [GOOD_ENTRY], "200 response with no images in data"),
        (200, f'["{SIGNED_URL}", ' + "[" * 100000, ""),
        (500, {"detail": SIGNED_URL, "data": [GOOD_ENTRY]}, "status 500, reply body not kept"),
        (500, f"<html>{SIGNED_URL} {b64(PNG)}</html>", "status 500, reply body not kept"),
        (500, "[" * 100000, "status 500, reply body not kept"),
    ],
    ids=[
        "success",
        "bad_image",
        "error_and_data",
        "cut_json",
        "list",
        "deep_nesting",
        "http_500",
        "http_500_html",
        "http_500_deep_nesting",
    ],
)
async def test_images_and_urls_are_not_reported(
    status: int, body: object, error_msg: Optional[str], caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    otel = OTelInstrumentation(service_name="test-service", enabled=True)
    exporter = InMemorySpanExporter()
    otel._provider.add_span_processor(SimpleSpanProcessor(exporter))
    with caplog.at_level(logging.DEBUG), patch.object(openai_client_module, "get_otel_instrumentation", return_value=otel):
        metric = await send(body, status=status)
        reports = await generate_report_files([metric])

    (span,) = exporter.get_finished_spans()
    outputs = {
        "body": metric.response_data,
        "error": str(metric.error),
        "span": span.to_json(),
        "log": caplog.text,
        "report": json.dumps([report.get_contents() for report in reports.values()]),
    }
    assert [name for name, text in outputs.items() if text and (b64(PNG)[:40] in text or "SECRET" in text)] == []
    assert "images.generations" in outputs["span"]
    if error_msg is None:
        assert metric.error is None
    else:
        assert metric.error is not None and metric.error.error_msg.startswith(error_msg)


# SGLang's own timing fields beside an image, one of them past the range of a float -> nothing of the body is kept.
async def test_reply_body_is_not_kept() -> None:
    metric = await send('{"created": true, "inference_time_s": 1e400, "data": [%s]}' % json.dumps(GOOD_ENTRY))
    assert metric.error is None
    assert not metric.response_data
