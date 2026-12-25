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
"""An audio or video clip sent by URL reaches the server, and its URL stays out of the client's own spans."""

import hashlib
import json
from unittest.mock import patch

import pytest
from fake_openai_server import FakeOpenAIServer, StreamEvent
from openai_client_harness import run_request_against

from inference_perf.apis.chat import ChatCompletionAPIData, ChatMessage
from inference_perf.client.modelserver import openai_client
from inference_perf.client.modelserver.otel_instrumentation import OTelInstrumentation, summarize_media
from inference_perf.config import APIConfig, APIType


# Input: a chat request whose audio (or video) part is a made-up signed URL ending in "?sig=not-a-real-key".
# Expected: the server receives that URL unchanged, and the span holds "[sha256:<16 hex>]" in its place.
@pytest.mark.parametrize("bare", [False, True], ids=["url_in_object", "url_as_string"])
@pytest.mark.parametrize("part_type", ["audio_url", "video_url"])
async def test_a_signed_clip_url_is_sent_but_not_recorded_in_the_span(part_type: str, bare: bool) -> None:
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    url = "https://clips.example/a?sig=not-a-real-key"
    otel = OTelInstrumentation(service_name="test-service", enabled=True)
    exporter = InMemorySpanExporter()
    otel._provider.add_span_processor(SimpleSpanProcessor(exporter))
    part: dict[str, object] = {"type": part_type, part_type: url if bare else {"url": url}}
    data = ChatCompletionAPIData(messages=[ChatMessage(role="user", content=[part])], max_tokens=8)
    with patch.object(openai_client, "get_otel_instrumentation", return_value=otel):
        async with FakeOpenAIServer(script=[StreamEvent("content", "ok")]) as server:
            await run_request_against(server.base_url, APIConfig(type=APIType.Chat, streaming=True), data)

    assert url in json.dumps(server.served[0].request_body)
    recorded = "".join(json.dumps(dict(span.attributes or {})) for span in exporter.get_finished_spans())
    assert f"[sha256:{hashlib.sha256(url.encode()).hexdigest()[:16]}]" in recorded
    assert "not-a-real-key" not in recorded


# Input: a video part holding an 8-byte clip as a base64 data URL.
# Expected: its span form keeps the type and size, "data:video/mp4;base64,[8 bytes, sha256:...]", as before this change.
def test_an_inline_clip_keeps_its_type_and_size_in_the_span() -> None:
    part = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAIGZ0eXA="}}
    assert "data:video/mp4;base64,[8 bytes, sha256:" in json.dumps(summarize_media([part]))
