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
"""Recorded audio and video parts replay as audio and video, from a trace file to the request body."""

import json
import re
from copy import copy
from multiprocessing.managers import SyncManager
from pathlib import Path
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import InferenceAPIData
from inference_perf.apis.chat import ChatCompletionAPIData, ChatMessage
from inference_perf.apis.request_body import build_request_body
from inference_perf.config import APIConfig, APIType, DataConfig, OTelTraceReplayConfig
from inference_perf.datagen.replay.otel_trace_replay_datagen import OTelTraceReplayDataGenerator
from inference_perf.datagen.replay.otel_trace_utils import (
    reconstruct_each_part_in_message_info,
    reconstruct_llm_input,
    reconstruct_llm_output,
)
from inference_perf.datagen.replay.wire_trace_converter import convert_wire_record
from inference_perf.payloads import MultimodalSpec, RequestMetrics, SyntheticAudioSpec, SyntheticMp4VideoSpec
from inference_perf.utils.mp_context import MP_CONTEXT

IMAGE_DATA = "iVBORw0KGgo="
AUDIO_DATA = "UklGRg=="
VIDEO_DATA = "AAAAIGZ0eXA="

TEXT: dict[str, object] = {"type": "text", "text": "hi"}
# What the server must receive for each kind of recorded media.
SENT: dict[str, dict[str, object]] = {
    "image": {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{IMAGE_DATA}"}},
    "audio": {"type": "input_audio", "input_audio": {"data": AUDIO_DATA, "format": "wav"}},
    "video": {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{VIDEO_DATA}"}},
}
# The same media as OTel GenAI blob parts.
BLOBS: dict[str, dict[str, object]] = {
    "image": {"type": "blob", "modality": "image", "mime_type": "image/png", "content": IMAGE_DATA},
    "audio": {"type": "blob", "modality": "audio", "mime_type": "audio/wav", "content": AUDIO_DATA},
    "video": {"type": "blob", "modality": "video", "mime_type": "video/mp4", "content": VIDEO_DATA},
}
PATHS = ["chat_message", "chat_tool_result", "responses_message", "responses_tool_output", "otel_parts", "otel_content"]


# Input: a request path and body. Output: one captured wire record whose reply is the text "ok".
def _record(path: str, request: dict[str, object]) -> dict[str, object]:
    if path == "/v1/responses":
        reply = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}
        done = {"type": "response.completed", "response": {"status": "completed", "output": [reply]}}
        response = f"data: {json.dumps(done)}\n\n"
    else:
        response = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})
    return {
        "path": path,
        "start_unix": 1_700_000_000.0,
        "total_ms": 1000,
        "status": 200,
        "headers": {"session_id": "s"},
        "request": json.dumps({"model": "m", **request}),
        "response": response,
    }


# Input: "chat_message", "audio", with_text=True. Output: the text of a .jsonl capture, or of a .json OTel
# trace for the otel_* paths, whose last message holds the text "hi" (when with_text) and one audio part.
def _trace_text(source: str, kind: str, with_text: bool) -> str:
    text = [TEXT] if with_text else []
    user = {"role": "user", "content": "go"}
    if source == "chat_message":
        message: dict[str, object] = {"role": "user", "content": [*text, SENT[kind]]}
        return json.dumps(_record("/v1/chat/completions", {"messages": [message]}))
    if source == "chat_tool_result":
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        asked = {"role": "assistant", "content": None, "tool_calls": [call]}
        result = {"role": "tool", "tool_call_id": "c1", "content": [*text, SENT[kind]]}
        return json.dumps(_record("/v1/chat/completions", {"messages": [user, asked, result]}))
    if source.startswith("responses"):
        image = {"type": "input_image", "image_url": f"data:image/png;base64,{IMAGE_DATA}"}
        content = [{"type": "input_text", "text": "hi"}] if with_text else []
        parts = [*content, image if kind == "image" else SENT[kind]]
        if source == "responses_message":
            return json.dumps(_record("/v1/responses", {"input": [{"type": "message", "role": "user", "content": parts}]}))
        items = [
            {"type": "message", "role": "user", "content": "go"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": parts},
        ]
        return json.dumps(_record("/v1/responses", {"input": items}))
    span = convert_wire_record(_record("/v1/chat/completions", {"messages": [user]}), "t", 1)
    assert span is not None
    if source == "otel_parts":
        message = {"role": "user", "parts": [*({"type": "text", "content": "hi"} for _ in text), BLOBS[kind]]}
    else:
        message = {"role": "user", "content": [*text, SENT[kind]]}
    span["attributes"]["gen_ai.input.messages"] = json.dumps([message])
    return json.dumps({"trace_id": "t", "spans": [span]})


# Input: a trace in the given form. Output: the last message's content as loaded, and as it stands in the request body.
async def _replayed(tmp_path: Path, source: str, kind: str, with_text: bool) -> tuple[object, object]:
    path = tmp_path / ("a.json" if source.startswith("otel") else "a.jsonl")
    path.write_text(_trace_text(source, kind, with_text) + "\n")
    api_config = APIConfig(type=APIType.Chat, streaming=False)
    config = DataConfig(type="otel_trace_replay", otel_trace_replay=OTelTraceReplayConfig(trace_files=[str(path)]))
    generator = OTelTraceReplayDataGenerator(api_config=api_config, config=config, tokenizer=None, num_workers=1)
    data = generator.load_lazy_data(generator.get_session_events(0)[0])
    assert isinstance(data, ChatCompletionAPIData)
    body = await build_request_body(data, api_config, model_name="m", max_tokens=8, ignore_eos=False, streaming=False)
    return data.messages[-1].content, body["messages"][-1]["content"]


# Input: a message holding one audio part and nothing else, on each input path (likewise image and video).
# Expected: the replayed message and the request body both hold exactly that part, [{"type": "input_audio", ...}].
@pytest.mark.parametrize("source", PATHS)
@pytest.mark.parametrize("kind", ["image", "audio", "video"])
async def test_a_media_only_message_reaches_the_request_body(tmp_path: Path, source: str, kind: str) -> None:
    assert await _replayed(tmp_path, source, kind, with_text=False) == ([SENT[kind]], [SENT[kind]])


# Input: a message holding the text "hi" and then one audio part, on each input path (likewise image and video).
# Expected: the replayed message and the request body both hold [text "hi", the media part], in that order.
@pytest.mark.parametrize("source", PATHS)
@pytest.mark.parametrize("kind", ["image", "audio", "video"])
async def test_text_and_media_reach_the_request_body_in_order(tmp_path: Path, source: str, kind: str) -> None:
    expected = [TEXT, SENT[kind]]
    assert await _replayed(tmp_path, source, kind, with_text=True) == (expected, expected)


# Input: an ordinary chat request with one generated audio clip (likewise one video clip), no trace involved.
# Expected: it sends the same part these tests expect from replay, once its base64 is swapped for the fixture's.
@pytest.mark.parametrize(
    "kind, data, spec",
    [
        ("audio", AUDIO_DATA, MultimodalSpec(audios=[SyntheticAudioSpec(duration=0.1, insertion_point=1.0)])),
        (
            "video",
            VIDEO_DATA,
            MultimodalSpec(videos=[SyntheticMp4VideoSpec(width=16, height=16, frames=1, insertion_point=1.0)]),
        ),
    ],
)
async def test_the_expected_part_is_what_an_ordinary_chat_request_sends(kind: str, data: str, spec: MultimodalSpec) -> None:
    chat = ChatCompletionAPIData(messages=[ChatMessage(role="user", content="hi")], max_tokens=8, multimodal_spec=spec)
    body = await chat.to_request_body("m", 8, False, False)
    parts = json.loads(re.sub(r"[A-Za-z0-9+/=]{40,}", data, json.dumps(body["messages"][0]["content"])))
    assert SENT[kind] in parts


# Input: OTel input messages. Output: a generator loaded from that one-call trace.
def _otel_replay(
    tmp_path: Path,
    messages: list[dict[str, object]],
    api_type: APIType = APIType.Chat,
    manager: SyncManager | None = None,
) -> OTelTraceReplayDataGenerator:
    span = convert_wire_record(_record("/v1/chat/completions", {"messages": [{"role": "user", "content": "go"}]}), "t", 1)
    assert span is not None
    span["attributes"]["gen_ai.input.messages"] = json.dumps(messages)
    path = tmp_path / "otel.json"
    path.write_text(json.dumps({"trace_id": "t", "spans": [span]}))
    config = DataConfig(type="otel_trace_replay", otel_trace_replay=OTelTraceReplayConfig(trace_files=[str(path)]))
    return OTelTraceReplayDataGenerator(
        api_config=APIConfig(type=api_type, streaming=False), config=config, tokenizer=None, mp_manager=manager
    )


# Input: a loaded generator. Output: the messages of its first request body, as the server receives them.
async def _sent_messages(generator: OTelTraceReplayDataGenerator) -> list[dict[str, object]]:
    data = generator.load_lazy_data(generator.get_session_events(0)[0])
    body = await data.to_request_body("m", max_tokens=8, ignore_eos=False, streaming=False)
    messages = body["messages"]
    assert isinstance(messages, list)
    return messages


# Input: [text, clip, text] and [clip, text, clip] in one message.
# Expected: the request holds the same parts in the same order.
@pytest.mark.parametrize("order", [("text", "audio", "text"), ("video", "text", "audio")])
async def test_clips_keep_their_place_among_the_text(tmp_path: Path, order: tuple[str, ...]) -> None:
    parts = [{"type": "text", "content": "hi"} if kind == "text" else BLOBS[kind] for kind in order]
    (message,) = await _sent_messages(_otel_replay(tmp_path, [{"role": "user", "parts": parts}]))
    assert message["content"] == [TEXT if kind == "text" else SENT[kind] for kind in order]


# Input: a tool result "72F" with an audio clip recorded after it in the same message.
# Expected: the tool message holds the text "72F" and then the clip.
async def test_a_clip_beside_a_tool_result_is_sent_with_that_result(tmp_path: Path) -> None:
    asked: dict[str, object] = {
        "role": "assistant",
        "parts": [{"type": "tool_call", "id": "c1", "name": "f", "arguments": {}}],
    }
    answer: dict[str, object] = {
        "role": "tool",
        "parts": [{"type": "tool_call_response", "id": "c1", "response": "72F"}, BLOBS["audio"]],
    }
    sent = await _sent_messages(_otel_replay(tmp_path, [{"role": "user", "content": "go"}, asked, answer]))
    assert sent[-1] == {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "72F"}, SENT["audio"]]}


# Input: an assistant message holding an audio clip and a tool call. Expected: the request keeps both.
async def test_a_clip_beside_a_tool_call_is_sent(tmp_path: Path) -> None:
    call = {"type": "tool_call", "id": "c1", "name": "f", "arguments": {}}
    asked: dict[str, object] = {"role": "assistant", "parts": [BLOBS["audio"], call]}
    answer: dict[str, object] = {"role": "tool", "parts": [{"type": "tool_call_response", "id": "c1", "response": "72F"}]}
    sent = await _sent_messages(_otel_replay(tmp_path, [{"role": "user", "content": "go"}, asked, answer]))
    assert sent[1]["content"] == [SENT["audio"]]
    assert sent[1]["tool_calls"]


# Input: blobs named only by MIME type. Expected: each is sent in its own shape, with the format servers expect
# ("audio/mpeg" -> "mp3", "Audio/WAV" -> "wav", flac as an "audio_url" data URL), never as an image.
@pytest.mark.parametrize(
    "mime_type, expected",
    [
        ("audio/mpeg", {"type": "input_audio", "input_audio": {"data": AUDIO_DATA, "format": "mp3"}}),
        ("audio/mp3", {"type": "input_audio", "input_audio": {"data": AUDIO_DATA, "format": "mp3"}}),
        ("audio/wave", {"type": "input_audio", "input_audio": {"data": AUDIO_DATA, "format": "wav"}}),
        ("audio/x-wav", {"type": "input_audio", "input_audio": {"data": AUDIO_DATA, "format": "wav"}}),
        ("Audio/WAV", {"type": "input_audio", "input_audio": {"data": AUDIO_DATA, "format": "wav"}}),
        # "input_audio" only takes wav and mp3.
        ("audio/flac;rate=16000", {"type": "audio_url", "audio_url": {"url": f"data:audio/flac;base64,{AUDIO_DATA}"}}),
        ("video/webm", {"type": "video_url", "video_url": {"url": f"data:video/webm;base64,{AUDIO_DATA}"}}),
    ],
)
async def test_a_blob_with_only_a_mime_type_is_sent_in_its_format(
    tmp_path: Path, mime_type: str, expected: dict[str, object]
) -> None:
    part = {"type": "blob", "mime_type": mime_type, "content": AUDIO_DATA}
    (message,) = await _sent_messages(_otel_replay(tmp_path, [{"role": "user", "parts": [part]}]))
    assert message["content"] == [expected]


# Input: a clip recorded by URL as an OTel uri part. Expected: the request carries that URL.
@pytest.mark.parametrize("kind", ["audio", "video"])
async def test_a_clip_recorded_by_url_is_sent_by_url(tmp_path: Path, kind: str) -> None:
    part = {"type": "uri", "modality": kind, "uri": "https://clips.example/a"}
    (message,) = await _sent_messages(_otel_replay(tmp_path, [{"role": "user", "parts": [part]}]))
    assert message["content"] == [{"type": f"{kind}_url", f"{kind}_url": {"url": "https://clips.example/a"}}]


# A clip whose bytes the trace lost, in each form a tracing tool leaves behind.
MISSING: list[tuple[str, dict[str, object]]] = [
    ("audio", {"type": "file", "modality": "audio", "file_id": "f1"}),
    ("video", {"type": "file", "modality": "video", "file_id": "f1"}),
    ("audio", {"type": "blob", "modality": "audio", "mime_type": "audio/wav"}),
    ("audio", {"type": "blob", "mime_type": "audio/wav"}),
    ("audio", {"type": "blob", "mime_type": "Audio/WAV"}),
    ("audio", {"type": "blob", "modality": "audio", "mime_type": "audio/wav", "content": "[REDACTED]"}),
    ("audio", {"type": "input_audio", "input_audio": {"data": "[4 bytes, sha256:0123456789abcdef]", "format": "wav"}}),
    ("video", {"type": "video_url", "video_url": {"url": "[REDACTED]"}}),
    # The bare word is itself valid base64.
    ("audio", {"type": "blob", "modality": "audio", "mime_type": "audio/wav", "content": "REDACTED"}),
    # One frame of a JPEG frame list is redacted.
    ("video", {"type": "video_url", "video_url": {"url": f"data:video/jpeg;base64,{VIDEO_DATA},REDACTED"}}),
    # Only ``video/jpeg`` is a frame list.
    ("video", {"type": "video_url", "video_url": {"url": f"data:video/jpeg2000;base64,{VIDEO_DATA},{VIDEO_DATA}"}}),
]


# Input: the text "hi" beside a clip whose bytes the trace lost, in each form a tracing tool leaves behind.
# Expected: only "hi" is sent, and one warning counts 1 audio (or video) part and no image.
@pytest.mark.parametrize("kind, part", MISSING)
async def test_a_clip_missing_from_the_trace_is_counted_and_not_sent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, kind: str, part: dict[str, object]
) -> None:
    messages: list[dict[str, object]] = [{"role": "user", "content": [TEXT, part]}]
    (message,) = await _sent_messages(_otel_replay(tmp_path, messages))
    assert message["content"] == "hi"
    warnings = [record.getMessage() for record in caplog.records if "missing from the trace" in record.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].startswith(f"1 {kind} part(s) in 1 call(s)")


# Input: text holding a Langfuse media token for a wav clip. Expected: counted as 1 audio part, not as an image.
@pytest.mark.parametrize("mime_type", ["audio/wav", "Audio/WAV"])
async def test_a_langfuse_audio_token_counts_as_audio(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, mime_type: str
) -> None:
    token = f"@@@langfuseMedia:type={mime_type}|id=x|source=base64_data_uri@@@"
    await _sent_messages(_otel_replay(tmp_path, [{"role": "user", "content": token}]))
    warnings = [record.getMessage() for record in caplog.records if "missing from the trace" in record.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].startswith("1 audio part(s) in 1 call(s)")


# Input: a trace whose clips are all present. Expected: no warning about missing parts.
async def test_a_trace_with_all_its_clips_logs_no_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    await _sent_messages(_otel_replay(tmp_path, [{"role": "user", "parts": [BLOBS["audio"], BLOBS["video"]]}]))
    assert "missing from the trace" not in caplog.text


# Input: the text "hi" and a PDF as a Chat Completions file part. Expected: "hi" alone, as before this change.
async def test_a_pdf_is_not_treated_as_a_clip(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    pdf = {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}}
    (message,) = await _sent_messages(_otel_replay(tmp_path, [{"role": "user", "content": [TEXT, pdf]}]))
    assert message["content"] == "hi"
    assert "missing from the trace" not in caplog.text


# Input: two assistant outputs that hold only an audio clip, with different bytes, as chat content or OTel parts.
# Expected: each has a non-empty text form, the two differ, and neither holds the base64.
@pytest.mark.parametrize("key", ["content", "parts"])
def test_outputs_with_different_clips_have_different_text(key: str) -> None:
    other = {**BLOBS["audio"], "content": "UklGRgAA"}
    first = reconstruct_llm_output({"role": "assistant", key: [BLOBS["audio"]]})
    second = reconstruct_llm_output({"role": "assistant", key: [other]})
    assert first.startswith("[audio:")
    assert second.startswith("[audio:")
    assert first != second
    assert AUDIO_DATA not in first


# Input: a replayed request. Output: its request metrics after the server answers "ok".
async def _request_metrics(data: InferenceAPIData, streaming: bool) -> RequestMetrics:
    response = MagicMock(status=200, headers={"content-type": "text/event-stream"})
    choice = {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    response.json = AsyncMock(return_value={"choices": [choice]})
    frame = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}

    # Yields the reply "ok" as one server-sent event and the end marker.
    async def chunks() -> AsyncGenerator[bytes, None]:
        yield f"data: {json.dumps(frame)}\n\ndata: [DONE]\n\n".encode()

    response.content.iter_any = chunks
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text, **kwargs: len(text.split())
    info = await data.process_response(response, APIConfig(type=APIType.Chat, streaming=streaming), tokenizer)
    return info.request_metrics


# Input: a chat request with a 4-byte audio clip, an 8-byte video clip and one video sent by URL, answered "ok".
# Expected: request metrics report 1 audio clip of 4 bytes, and 2 video clips of which one has a known size, 8 bytes.
@pytest.mark.parametrize("streaming", [False, True])
async def test_request_metrics_count_the_replayed_clips(tmp_path: Path, streaming: bool) -> None:
    remote = {"type": "uri", "modality": "video", "uri": "https://clips.example/a"}
    parts = [BLOBS["audio"], BLOBS["video"], remote]
    generator = _otel_replay(tmp_path, [{"role": "user", "parts": parts}])
    data = generator.load_lazy_data(generator.get_session_events(0)[0])
    metrics = await _request_metrics(data, streaming)
    assert metrics.audio is not None and metrics.video is not None
    assert (metrics.audio.count, [clip.bytes for clip in metrics.audio.instances]) == (1, [4])
    assert (metrics.video.count, [clip.bytes for clip in metrics.video.instances]) == (2, [8])


# Input: a video recorded as two comma-separated JPEG frames (4 and 8 bytes), the form vLLM reads as video/jpeg.
# Expected: it is sent unchanged and counted as one video of 12 bytes.
async def test_a_video_of_jpeg_frames_is_sent_whole(tmp_path: Path) -> None:
    url = f"data:video/jpeg;base64,{AUDIO_DATA},{VIDEO_DATA}"
    part = {"type": "video_url", "video_url": {"url": url}}
    generator = _otel_replay(tmp_path, [{"role": "user", "content": [part]}])
    (message,) = await _sent_messages(generator)
    assert message["content"] == [part]
    metrics = await _request_metrics(generator.load_lazy_data(generator.get_session_events(0)[0]), streaming=False)
    assert metrics.video is not None
    assert [clip.bytes for clip in metrics.video.instances] == [12]


@pytest.mark.parametrize("key", ["parts", "content"])
@pytest.mark.parametrize("mime_type", ["video/jpeg;fps=1", "video/jpeg ;fps=1"])
async def test_parameterized_jpeg_frames_reach_request_and_metrics(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, key: str, mime_type: str
) -> None:
    frames = f"{AUDIO_DATA},{VIDEO_DATA}"
    part = {"type": "blob", "modality": "video", "mime_type": mime_type, "content": frames}
    text = TEXT if key == "content" else {"type": "text", "content": "hi"}
    generator = _otel_replay(tmp_path, [{"role": "user", key: [text, part]}])
    (message,) = await _sent_messages(generator)
    assert message["content"] == [TEXT, {"type": "video_url", "video_url": {"url": f"data:video/jpeg;base64,{frames}"}}]
    metrics = await _request_metrics(generator.load_lazy_data(generator.get_session_events(0)[0]), streaming=False)
    assert metrics.video is not None
    assert (metrics.video.count, [clip.bytes for clip in metrics.video.instances]) == (1, [12])
    assert "missing from the trace" not in caplog.text


# Input: the text "hi" beside a clip whose bytes the trace lost, as a content list and as OTel parts.
# Expected: the request metrics report no audio and no video, since no clip was sent.
@pytest.mark.parametrize("key", ["content", "parts"])
@pytest.mark.parametrize("kind, part", MISSING)
async def test_request_metrics_leave_out_a_clip_missing_from_the_trace(
    tmp_path: Path, key: str, kind: str, part: dict[str, object]
) -> None:
    text = TEXT if key == "content" else {"type": "text", "content": "hi"}
    generator = _otel_replay(tmp_path, [{"role": "user", key: [text, part]}])
    data = generator.load_lazy_data(generator.get_session_events(0)[0])
    metrics = await _request_metrics(data, streaming=False)
    assert (metrics.audio, metrics.video) == (None, None)


# Input: a user message with clips, replayed to the Anthropic Messages API, which has no audio or video block.
# Expected: each clip becomes "[audio omitted]" or "[video omitted]" in place, and an image beside it is still sent.
@pytest.mark.parametrize(
    "parts, expected",
    [
        ([BLOBS["audio"]], ["[audio omitted]"]),
        ([{"type": "text", "content": "hi"}, BLOBS["video"]], ["hi [video omitted]"]),
        ([BLOBS["image"], BLOBS["audio"]], ["image", "[audio omitted]"]),
    ],
)
async def test_an_anthropic_target_gets_text_in_place_of_a_clip(
    tmp_path: Path, parts: list[dict[str, object]], expected: list[str]
) -> None:
    generator = _otel_replay(tmp_path, [{"role": "user", "parts": parts}], APIType.AnthropicMessages)
    (message,) = await _sent_messages(generator)
    content = message["content"]
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
    assert isinstance(blocks, list)
    assert [block["text"] if block["type"] == "text" else block["type"] for block in blocks] == expected


# Input: a clip replayed to the Anthropic API by two workers, twice each.
# Expected: one warning in total that clips are replaced by text.
async def test_the_omitted_clip_warning_is_logged_once_for_all_workers(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with MP_CONTEXT.Manager() as manager:
        messages: list[dict[str, object]] = [{"role": "user", "parts": [BLOBS["audio"]]}]
        generator = _otel_replay(tmp_path, messages, APIType.AnthropicMessages, manager)
        for worker in (generator, copy(generator)):
            await _sent_messages(worker)
            await _sent_messages(worker)
    assert caplog.text.count("no audio or video input") == 1


# Input: a clip replayed twice to the Anthropic API by one process with no shared manager. Expected: one warning.
async def test_the_omitted_clip_warning_is_logged_once_without_workers(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    generator = _otel_replay(tmp_path, [{"role": "user", "parts": [BLOBS["audio"]]}], APIType.AnthropicMessages)
    await _sent_messages(generator)
    await _sent_messages(generator)
    assert caplog.text.count("no audio or video input") == 1


# Input: a prompt message holding one audio blob, as OTel parts, as a content list, and inside a tool result.
# Expected: its text form, which token estimates and input matching read, holds a digest and not the base64.
@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "parts": [BLOBS["audio"]]},
        {"role": "user", "content": [BLOBS["audio"]]},
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": "c1", "response": [BLOBS["audio"]]}]},
    ],
    ids=["parts", "content", "tool_result"],
)
def test_the_text_form_of_a_prompt_holds_a_digest_of_a_clip(message: dict[str, object]) -> None:
    text = reconstruct_llm_input(message)
    assert "[audio:" in text
    assert AUDIO_DATA not in text


# Input: a recorded output whose only part is a video sent by URL, which has no "content" key.
# Expected: its one part text is a video digest.
def test_a_recorded_output_may_hold_a_clip_sent_by_url() -> None:
    part = {"type": "uri", "modality": "video", "uri": "https://clips.example/a"}
    (text,) = reconstruct_each_part_in_message_info({"role": "assistant", "parts": [part]})["parts_text"]
    assert text.startswith("[video:")


# Input: a tool result "72F" and an audio clip in one "content" list, not in "parts".
# Expected: the tool message holds the text "72F" and then the clip.
async def test_a_clip_beside_a_tool_result_in_a_content_list_is_sent(tmp_path: Path) -> None:
    asked: dict[str, object] = {
        "role": "assistant",
        "parts": [{"type": "tool_call", "id": "c1", "name": "f", "arguments": {}}],
    }
    answer: dict[str, object] = {
        "role": "tool",
        "content": [{"type": "tool_call_response", "id": "c1", "response": "72F"}, SENT["audio"]],
    }
    sent = await _sent_messages(_otel_replay(tmp_path, [{"role": "user", "content": "go"}, asked, answer]))
    assert sent[-1] == {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "72F"}, SENT["audio"]]}


# Input: a tool call whose arguments quote a Langfuse audio token. Expected: no warning, since the model wrote it.
async def test_a_media_token_in_tool_arguments_is_not_a_missing_clip(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    arguments = {"note": "@@@langfuseMedia:type=audio/wav|id=x|source=base64_data_uri@@@"}
    asked: dict[str, object] = {
        "role": "assistant",
        "parts": [{"type": "tool_call", "id": "c1", "name": "f", "arguments": arguments}],
    }
    answer: dict[str, object] = {"role": "tool", "parts": [{"type": "tool_call_response", "id": "c1", "response": "72F"}]}
    await _sent_messages(_otel_replay(tmp_path, [{"role": "user", "content": "go"}, asked, answer]))
    assert "missing from the trace" not in caplog.text
