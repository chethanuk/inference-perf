# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Replay keeps recorded audio and video input parts, in their recorded position."""

import json
from typing import Any

import pytest

from inference_perf.datagen.replay.otel_trace_to_replay_graph import build_graph, build_raw_calls
from inference_perf.datagen.replay.wire_trace_converter import convert_wire_record

AUDIO: dict[str, Any] = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
MP3: dict[str, Any] = {"type": "input_audio", "input_audio": {"data": "SUQzBA==", "format": "mp3"}}
VIDEO: dict[str, Any] = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAIGZ0eXA="}}
IMAGE: dict[str, Any] = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
BEFORE = {"type": "text", "text": "before"}
AFTER = {"type": "text", "text": "after"}


# A span with one user message -> the content of that message in the replay graph.
def replayed(span: dict[str, Any]) -> Any:
    calls, _ = build_raw_calls([span])
    (event,) = build_graph(calls).events.values()
    (message,) = event.call.messages
    assert message["role"] == "user"
    return message["content"]


# A Chat Completions wire request replays its content list unchanged; the image case is the control.
@pytest.mark.parametrize(
    "content",
    [[BEFORE, IMAGE, AFTER], [BEFORE, AUDIO, AFTER], [BEFORE, MP3, AFTER], [BEFORE, VIDEO, AFTER], [IMAGE, AUDIO, VIDEO], [AUDIO]],
    ids=["image-control", "wav", "mp3", "video", "mixed", "audio-only"],
)
def test_wire_capture_replays_media_in_place(content: list[dict[str, Any]]) -> None:
    record = {"path": "/v1/chat/completions", "start_unix": 1, "request": {"messages": [{"role": "user", "content": content}]}}
    span = convert_wire_record(record, "trace")
    assert span is not None
    assert replayed(span) == content


# A span recording [before, media, after] as OTel blob parts or an OpenAI content list replays it in that order.
@pytest.mark.parametrize(
    "key, recorded, expected",
    [
        ("parts", {"type": "blob", "modality": "audio", "mime_type": "audio/wav", "content": "UklGRg=="}, AUDIO),
        ("parts", {"type": "blob", "modality": "video", "mime_type": "video/mp4", "content": "AAAAIGZ0eXA="}, VIDEO),
        ("content", AUDIO, AUDIO),
        ("content", VIDEO, VIDEO),
    ],
    ids=["audio-blob", "video-blob", "audio-content", "video-content"],
)
def test_otel_span_replays_media_in_place(key: str, recorded: dict[str, Any], expected: dict[str, Any]) -> None:
    field = "content" if key == "parts" else "text"
    before, after = ({"type": "text", field: word} for word in ("before", "after"))
    message = {"role": "user", key: [before, recorded, after]}
    attributes = {"gen_ai.operation.name": "chat", "gen_ai.input.messages": json.dumps([message])}
    span = {"span_id": "s1", "start_time": "2026-01-01T00:00:00Z", "attributes": attributes}
    assert replayed(span) == [BEFORE, expected, AFTER]

