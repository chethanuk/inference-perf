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
"""Cohere's v2 chat API as vLLM serves it (``POST /cohere/v2/chat``).

vLLM registers the route only when it runs with ``VLLM_ENABLE_COHERE_API=1`` and the
``cohere`` package is installed. Streamed text and reasoning come from ``content-delta``
events; the finish reason, the counts and an in-stream failure come from ``message-end``.
"""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Optional, TypedDict

from aiohttp import ClientResponse

from inference_perf.apis.base import InferenceAPIData, InferenceInfo, StreamedResponseMetrics, UnaryResponseMetrics
from inference_perf.apis.chat import ChatMessage
from inference_perf.apis.cohere import cohere_failure, cohere_finish_reason, cohere_usage
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, InvalidResponseError, in_band_error
from inference_perf.apis.streaming_parser import parse_sse_stream
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer

logger = logging.getLogger(__name__)

# Set once a reply has output tokens but no text. A server that sends text in a shape this module
# does not read does so on every reply, so one warning per process is enough.
_warned_tokens_without_text = False


class CohereMessage(TypedDict):
    role: str
    content: str


def _message_text(message: ChatMessage) -> str:
    if message.content is None or isinstance(message.content, str):
        return message.content or ""
    for part in message.content:
        if part.get("type") != "text":
            raise ValueError(f"api.type cohere_chat sends text input only; got a '{part.get('type')}' content part")
    return "".join(str(part.get("text") or "") for part in message.content)


def cohere_message(message: ChatMessage) -> CohereMessage:
    """One chat message as a Cohere v2 message."""
    if message.role == "tool" or message.tool_calls:
        raise ValueError("api.type cohere_chat does not send tool calls or tool results yet")
    return {"role": message.role, "content": _message_text(message)}


def cohere_output_text(body: Mapping[str, object]) -> tuple[str, str]:
    """Output text and reasoning text of a unary reply's ``message``."""
    message = body.get("message")
    if not isinstance(message, dict):
        return "", ""
    content = message.get("content")
    blocks = [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []
    text = "".join(str(block.get("text") or "") for block in blocks)
    thinking = "".join(str(block.get("thinking") or "") for block in blocks)
    return text, thinking


def _delta_message(data: Mapping[str, object]) -> Mapping[str, object]:
    delta = data.get("delta")
    message = delta.get("message") if isinstance(delta, dict) else None
    return message if isinstance(message, dict) else {}


def _content_delta(data: Mapping[str, object], key: str) -> Optional[str]:
    content = _delta_message(data).get("content") if data.get("type") == "content-delta" else None
    text = content.get(key) if isinstance(content, dict) else None
    return str(text) if text else None


def cohere_delta_text(data: Mapping[str, object]) -> Optional[str]:
    """Output text of one stream event, None if it carries none."""
    return _content_delta(data, "text")


def cohere_delta_reasoning(data: Mapping[str, object]) -> Optional[str]:
    """Reasoning text of one stream event.

    A vLLM server that runs with ``cohere_is_reasoning_model`` off streams all reasoning as ``tool-plan-delta``
    events, also when the request has no tools.
    """
    if data.get("type") == "tool-plan-delta":
        plan = _delta_message(data).get("tool_plan")
        return str(plan) if plan else None
    return _content_delta(data, "thinking")


@dataclass
class _StreamState:
    # The delta of the message-end event: finish reason, usage and any error.
    end: Optional[Mapping[str, object]] = None
    error: Optional[str] = None


def _build_cohere_stream_handler() -> tuple[Callable[[Mapping[str, object]], Optional[str]], _StreamState]:
    state = _StreamState()

    def extract_content(data: Mapping[str, object]) -> Optional[str]:
        delta = data.get("delta")
        if data.get("type") == "message-end" and isinstance(delta, dict):
            state.end = delta
            state.error = cohere_failure(delta)
        return cohere_delta_text(data)

    return extract_content, state


def _count_generated_tokens(tokenizer: CustomTokenizer, output_text: str, reasoning_text: str) -> int:
    # A continuation, not a sequence start: no special tokens, as the chat path counts it.
    total = tokenizer.count_tokens(output_text, add_special_tokens=False)
    if reasoning_text:
        total += tokenizer.count_tokens(reasoning_text, add_special_tokens=False)
    return total


def _warn_tokens_without_text(usage: Mapping[str, object]) -> None:
    global _warned_tokens_without_text
    tokens = usage.get("completion_tokens")
    # One token is a normal empty reply: the model stopped at once and the server counted the stop token.
    if _warned_tokens_without_text or not isinstance(tokens, int) or tokens <= 1:
        return
    _warned_tokens_without_text = True
    logger.warning(
        "A Cohere reply reports %d output tokens but no text or reasoning was read from it. It counts as a success, "
        "without time to first token. The server may send text in a shape this client does not read. "
        "Logged once per process.",
        tokens,
    )


class CohereChatAPIData(InferenceAPIData):
    messages: list[ChatMessage]
    max_tokens: int = 0

    def get_api_type(self) -> APIType:
        return APIType.CohereChat

    def get_route(self) -> str:
        return "/cohere/v2/chat"

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        if self.max_tokens == 0:
            self.max_tokens = max_tokens
        # vLLM's Cohere request has no ignore_eos field, so the server may stop before max_tokens.
        return {
            "model": effective_model_name,
            "messages": [cohere_message(m) for m in self.messages],
            "max_tokens": self.max_tokens,
            "stream": streaming,
        }

    def _input_tokens(self, usage: Optional[Mapping[str, object]], tokenizer: CustomTokenizer) -> int:
        prompt_tokens = usage.get("prompt_tokens") if usage else None
        if isinstance(prompt_tokens, int):
            return prompt_tokens
        return sum(tokenizer.count_tokens(_message_text(m)) for m in self.messages if m.content)

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        if config.streaming:
            extract_content, state = _build_cohere_stream_handler()
            parsed = await parse_sse_stream(
                response, extract_content=extract_content, extract_reasoning=cohere_delta_reasoning
            )
            if state.error is not None:
                raise InBandError(state.error, parsed.raw_content)
            end = state.end or {}
            finish_reason = cohere_finish_reason(end)
            # vLLM ends every stream with message-end, so without one the reply was cut short.
            if finish_reason is None:
                raise InvalidResponseError("Cohere stream ended without a finish reason", parsed.raw_content)
            usage = cohere_usage(end.get("usage"))
            if not parsed.output_text and not parsed.reasoning_text:
                if usage is None:
                    raise EmptyResponseError(parsed.raw_content)
                _warn_tokens_without_text(usage)
            return InferenceInfo(
                request_metrics=RequestMetrics(text=Text(input_tokens=self._input_tokens(usage, tokenizer))),
                response_metrics=StreamedResponseMetrics(
                    response_chunks=parsed.response_chunks,
                    chunk_times=parsed.chunk_times,
                    output_tokens=_count_generated_tokens(tokenizer, parsed.output_text, parsed.reasoning_text),
                    output_token_times=parsed.generated_chunk_times,
                    server_usage=usage,
                    finish_reason=finish_reason,
                    reasoning_chunks=parsed.reasoning_chunks,
                    reasoning_chunk_times=parsed.reasoning_chunk_times,
                ),
                lora_adapter=lora_adapter,
                extra_info={"raw_response": parsed.raw_content, "output_text": parsed.output_text},
            )

        data = await response.json()
        if not isinstance(data, dict):
            raise EmptyResponseError()
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(data) or cohere_failure(data)) is not None:
            raise InBandError(error_payload)
        finish_reason = cohere_finish_reason(data)
        if finish_reason is None or not isinstance(data.get("message"), dict):
            raise InvalidResponseError("200 response is not a Cohere chat reply: it needs message and finish_reason")
        output_text, reasoning_text = cohere_output_text(data)
        usage = cohere_usage(data.get("usage"))
        if not output_text and not reasoning_text:
            if usage is None:
                raise EmptyResponseError()
            _warn_tokens_without_text(usage)
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=self._input_tokens(usage, tokenizer))),
            response_metrics=UnaryResponseMetrics(
                output_tokens=_count_generated_tokens(tokenizer, output_text, reasoning_text),
                server_usage=usage,
                finish_reason=finish_reason,
            ),
            lora_adapter=lora_adapter,
            extra_info={"output_text": output_text},
        )
