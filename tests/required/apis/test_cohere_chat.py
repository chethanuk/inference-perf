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
"""Unit tests for api.type cohere_chat: request bodies, stream and unary parsing, and errors."""

import json
from collections.abc import AsyncGenerator, Mapping
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import ChatMessage, CohereChatAPIData, StreamedResponseMetrics, cohere_chat
from inference_perf.apis.base import RequestLifecycleMetric, parse_error_message
from inference_perf.apis.cohere_chat import cohere_message
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, InvalidResponseError
from inference_perf.config import APIConfig, APIType, ResponseFormat
from inference_perf.reportgen.base import compute_request_latency_metrics, reported_output_tokens


# Counts whitespace-separated words, so "a b c" -> 3.
def _mock_tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens.side_effect = lambda text, *args, **kwargs: len((text or "").split())
    return tokenizer


# A unary response whose JSON body is `payload`.
def _mock_response(payload: object) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=payload)
    return response


# A streamed response that sends each payload as one bare "data:" frame, as vLLM's route does.
def _mock_stream_response(payloads: list[str]) -> MagicMock:
    response = MagicMock()

    async def mock_iter_any() -> AsyncGenerator[bytes, None]:
        for payload in payloads:
            yield f"data: {payload}\n\n".encode()

    response.content.iter_any = mock_iter_any
    return response


# A content-delta event whose content holds `fields`, e.g. text="hi" or thinking="hmm".
def _content(**fields: str) -> str:
    return json.dumps({"type": "content-delta", "index": 0, "delta": {"message": {"content": fields}}})


# The message-end event, whose delta holds `fields`.
def _end(**fields: object) -> str:
    return json.dumps({"type": "message-end", "delta": fields})


# A usage object with the same counts in both blocks, as vLLM writes it.
def _usage(input_tokens: float, output_tokens: float) -> dict[str, object]:
    counts = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    return {"billed_units": counts, "tokens": counts}


# One user message with the given text.
def _request(text: str = "hello") -> CohereChatAPIData:
    return CohereChatAPIData(messages=[ChatMessage(role="user", content=text)])


START = json.dumps({"type": "message-start", "id": "c1", "delta": {"message": {"role": "assistant"}}})
STREAMING = APIConfig(type=APIType.CohereChat, streaming=True)
UNARY = APIConfig(type=APIType.CohereChat, streaming=False)


# A system and a user message -> plain role/content messages. The request's own max_tokens 7 beats the
# client's 30, and 0 takes the client's. There is no ignore_eos key: vLLM's Cohere route has no such field.
@pytest.mark.parametrize("own_max_tokens, sent", [(7, 7), (0, 30)])
async def test_cohere_chat_request_body(own_max_tokens: int, sent: int) -> None:
    data = CohereChatAPIData(
        messages=[ChatMessage(role="system", content="be brief"), ChatMessage(role="user", content="hello")],
        max_tokens=own_max_tokens,
    )

    body = await data.to_request_body(effective_model_name="m", max_tokens=30, ignore_eos=True, streaming=True)

    assert data.get_route() == "/cohere/v2/chat"
    assert body == {
        "model": "m",
        "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"}],
        "max_tokens": sent,
        "stream": True,
    }
    assert data.requested_max_tokens(body) == sent


# Text parts are joined into one string; missing content is an empty string.
@pytest.mark.parametrize(
    "content, expected",
    [([{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}], "hello"), (None, "")],
)
def test_cohere_message_text(content: list[dict[str, object]] | None, expected: str) -> None:
    assert cohere_message(ChatMessage(role="user", content=content)) == {"role": "user", "content": expected}


# A tool result, an assistant tool call or an image part -> ValueError instead of a body that drops it.
@pytest.mark.parametrize(
    "message, error",
    [
        (ChatMessage(role="tool", content="42", tool_call_id="call_1"), "tool calls or tool results"),
        (
            ChatMessage(
                role="assistant",
                tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
            ),
            "tool calls or tool results",
        ),
        (
            ChatMessage(role="user", content=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]),
            "'image_url' content part",
        ),
    ],
    ids=["tool result", "tool call", "image"],
)
def test_cohere_message_refuses_what_it_cannot_send(message: ChatMessage, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        cohere_message(message)


# Two thinking deltas in either event vLLM uses for reasoning, then two text deltas and message-end -> output text
# from the text deltas only, input tokens, usage and finish reason from message-end, and output tokens counted by
# the client (2 + 2). vLLM uses tool-plan-delta for reasoning even when the request has no tools.
@pytest.mark.parametrize("event", ["content-delta", "tool-plan-delta"])
async def test_cohere_chat_streaming_reads_text_reasoning_and_message_end(event: str) -> None:
    def reasoning(text: str) -> str:
        message = {"content": {"thinking": text}} if event == "content-delta" else {"tool_plan": text}
        return json.dumps({"type": event, "delta": {"message": message}})

    payloads = [
        START,
        reasoning("let me"),
        reasoning(" "),
        _content(text="hello"),
        _content(text=" back"),
        _end(finish_reason="MAX_TOKENS", usage=_usage(7.0, 5.0)),
        "[DONE]",
    ]

    info = await _request("hello there").process_response(
        response=_mock_stream_response(payloads), config=STREAMING, tokenizer=_mock_tokenizer()
    )

    assert info.request_metrics.text.input_tokens == 7
    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert info.response_metrics.output_tokens == 4
    assert info.response_metrics.server_usage == {"prompt_tokens": 7, "completion_tokens": 5}
    assert info.response_metrics.finish_reason == "MAX_TOKENS"
    assert info.extra_info["output_text"] == "hello back"
    assert len(info.response_metrics.reasoning_chunk_times) == 2
    assert len(info.response_metrics.output_token_times) == 4


# message-end without usage -> a success whose input tokens are the client's count of the prompt.
async def test_cohere_chat_streaming_without_usage_counts_prompt() -> None:
    payloads = [START, _content(text="ok"), _end(finish_reason="COMPLETE"), "[DONE]"]

    info = await _request("one two three").process_response(
        response=_mock_stream_response(payloads), config=STREAMING, tokenizer=_mock_tokenizer()
    )

    assert info.request_metrics.text.input_tokens == 3
    assert info.response_metrics is not None
    assert info.response_metrics.server_usage is None


# Text and then no readable message-end -> InvalidResponseError: the reply was cut short, so it is no success.
@pytest.mark.parametrize(
    "tail",
    [[], ["[DONE]"], ['{"type": "message-end", "delta": {"finish_'], [_end(usage=_usage(1, 1))]],
    ids=["connection closed", "early DONE", "broken message-end", "no finish reason"],
)
async def test_cohere_chat_streaming_cut_short_raises(tail: list[str]) -> None:
    response = _mock_stream_response([START, _content(text="partial"), *tail])

    with pytest.raises(InvalidResponseError):
        await _request().process_response(response=response, config=STREAMING, tokenizer=_mock_tokenizer())


# vLLM reports a failure inside a 200 stream as a message-end with an error -> InBandError with its message.
async def test_cohere_chat_streaming_error_raises() -> None:
    payloads = [START, _content(text="a"), _end(error="boom", finish_reason="ERROR"), "[DONE]"]

    with pytest.raises(InBandError) as raised:
        await _request().process_response(
            response=_mock_stream_response(payloads), config=STREAMING, tokenizer=_mock_tokenizer()
        )

    assert parse_error_message(str(raised.value)) == "boom"


# Each of text, reasoning and usage alone makes a finished stream a success.
@pytest.mark.parametrize(
    "payloads",
    [
        [_content(text="hi"), _end(finish_reason="COMPLETE")],
        [_content(thinking="think"), _end(finish_reason="COMPLETE")],
        [_end(finish_reason="COMPLETE", usage=_usage(2, 0))],
    ],
    ids=["text only", "reasoning only", "usage only"],
)
async def test_cohere_chat_streaming_any_one_of_text_reasoning_or_usage_succeeds(payloads: list[str]) -> None:
    info = await _request().process_response(
        response=_mock_stream_response(payloads), config=STREAMING, tokenizer=_mock_tokenizer()
    )

    assert info.response_metrics is not None


# A finished stream with no text, reasoning or usage -> EmptyResponseError.
async def test_cohere_chat_streaming_empty_raises() -> None:
    response = _mock_stream_response([START, _end(finish_reason="COMPLETE"), "[DONE]"])

    with pytest.raises(EmptyResponseError):
        await _request().process_response(response=response, config=STREAMING, tokenizer=_mock_tokenizer())


# Two replies in which the server counts 12 output tokens but no text can be read -> both succeed, the
# report shows 12 output tokens and no time to first token, and one warning tells the user.
@pytest.mark.parametrize("config", [STREAMING, UNARY], ids=["streaming", "unary"])
async def test_cohere_chat_warns_once_about_tokens_without_text(
    config: APIConfig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(cohere_chat, "_warned_tokens_without_text", False)
    body = {"finish_reason": "COMPLETE", "message": {"content": [{"type": "new", "words": "hi"}]}, "usage": _usage(4, 12)}

    for _ in range(2):
        response = _mock_stream_response([START, _content(words="hi"), _end(finish_reason="COMPLETE", usage=_usage(4, 12))])
        response.json = AsyncMock(return_value=body)
        info = await _request().process_response(response=response, config=config, tokenizer=_mock_tokenizer())
        assert info.response_metrics is not None
        assert info.response_metrics.output_tokens == 0
        assert reported_output_tokens(info.response_metrics) == 12
        metric = RequestLifecycleMetric(
            scheduled_time=0.0, start_time=0.0, end_time=1.0, request_data="r", info=info, error=None
        )
        assert compute_request_latency_metrics(metric).get("time_to_first_token") is None

    warnings = [r.getMessage() for r in caplog.records if r.name == cohere_chat.__name__]
    assert len(warnings) == 1
    assert "reports 12 output tokens but no text or reasoning" in warnings[0]


# An empty reply with one output token (the stop token) is normal, and so is one whose text was read -> no warning.
@pytest.mark.parametrize(
    "payloads",
    [
        [_end(finish_reason="COMPLETE", usage=_usage(4, 1))],
        [_content(text="hi"), _end(finish_reason="COMPLETE", usage=_usage(4, 12))],
        [_content(thinking="hm"), _end(finish_reason="COMPLETE", usage=_usage(4, 12))],
    ],
    ids=["stop token only", "text read", "reasoning read"],
)
async def test_cohere_chat_does_not_warn_about_normal_replies(
    payloads: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(cohere_chat, "_warned_tokens_without_text", False)

    await _request().process_response(response=_mock_stream_response(payloads), config=STREAMING, tokenizer=_mock_tokenizer())

    assert [r for r in caplog.records if r.name == cohere_chat.__name__] == []


# A unary body with a thinking block and a text block -> text from the text block, both counted as output (3 + 2),
# and usage and finish reason from the body.
async def test_cohere_chat_unary_reads_content_blocks() -> None:
    content = [{"type": "thinking", "thinking": "let me think"}, {"type": "text", "text": "hi there"}]
    body = {
        "id": "c1",
        "finish_reason": "COMPLETE",
        "message": {"role": "assistant", "content": content},
        "usage": _usage(4.0, 6.0),
    }

    info = await _request().process_response(response=_mock_response(body), config=UNARY, tokenizer=_mock_tokenizer())

    assert info.request_metrics.text.input_tokens == 4
    assert info.response_metrics is not None
    assert info.response_metrics.output_tokens == 5
    assert info.response_metrics.server_usage == {"prompt_tokens": 4, "completion_tokens": 6}
    assert info.response_metrics.finish_reason == "COMPLETE"
    assert info.extra_info["output_text"] == "hi there"


# A 200 body with an error object, an error string or finish reason ERROR -> InBandError.
@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": "model not found", "type": "NotFoundError", "code": 404}},
        {"error": "boom", "finish_reason": "COMPLETE", "message": {"role": "assistant", "content": None}},
        {"finish_reason": "ERROR", "message": {"role": "assistant", "content": None}},
    ],
    ids=["error object", "error text", "finish reason ERROR"],
)
async def test_cohere_chat_unary_failure_raises(body: Mapping[str, object]) -> None:
    with pytest.raises(InBandError):
        await _request().process_response(response=_mock_response(body), config=UNARY, tokenizer=_mock_tokenizer())


# Usage alone does not make a reply: without a message object or a finish reason -> InvalidResponseError.
@pytest.mark.parametrize(
    "fields",
    [{"finish_reason": "COMPLETE"}, {"finish_reason": "COMPLETE", "message": "hi"}, {"message": {"role": "assistant"}}],
    ids=["no message", "message is text", "no finish reason"],
)
async def test_cohere_chat_unary_wrong_shape_raises(fields: Mapping[str, object]) -> None:
    body = {**fields, "usage": _usage(4, 6)}

    with pytest.raises(InvalidResponseError):
        await _request().process_response(response=_mock_response(body), config=UNARY, tokenizer=_mock_tokenizer())


# Each of text, reasoning and usage alone makes a unary reply a success; content is null when there is no text.
@pytest.mark.parametrize(
    "message, usage",
    [
        ({"content": [{"type": "text", "text": "hi"}]}, None),
        ({"content": [{"type": "thinking", "thinking": "think"}]}, None),
        ({"content": None}, _usage(2, 0)),
    ],
    ids=["text only", "reasoning only", "usage only"],
)
async def test_cohere_chat_unary_any_one_of_text_reasoning_or_usage_succeeds(
    message: Mapping[str, object], usage: Mapping[str, object] | None
) -> None:
    body = {"finish_reason": "COMPLETE", "message": message, "usage": usage}

    info = await _request().process_response(response=_mock_response(body), config=UNARY, tokenizer=_mock_tokenizer())

    assert info.response_metrics is not None


# A reply with no text and no usage, or a body that is not an object -> EmptyResponseError.
@pytest.mark.parametrize("body", [{"finish_reason": "COMPLETE", "message": {"content": []}}, []], ids=["no output", "a list"])
async def test_cohere_chat_unary_empty_raises(body: object) -> None:
    with pytest.raises(EmptyResponseError):
        await _request().process_response(response=_mock_response(body), config=UNARY, tokenizer=_mock_tokenizer())


# response_format with api.type cohere_chat -> config error, since the request would not carry it.
def test_cohere_chat_rejects_response_format() -> None:
    with pytest.raises(ValueError, match="response_format is not supported for the cohere_chat API"):
        APIConfig(type=APIType.CohereChat, response_format=ResponseFormat(name="r", json_schema={"type": "object"}))
