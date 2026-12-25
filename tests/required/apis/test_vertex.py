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
"""Unit tests for TGI's /vertex route: the wrapped request body and the response parse."""

from typing import Mapping
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from inference_perf.apis import (
    ChatCompletionAPIData,
    ChatMessage,
    TGIGenerateAPIData,
    UnaryResponseMetrics,
    VertexAPIData,
)
from inference_perf.apis.response_errors import EmptyResponseError, InBandError
from inference_perf.config import APIConfig, APIType

CONFIG = APIConfig(type=APIType.Vertex)


# A /vertex request wrapping /generate's body for the prompt "one two three", at most 8 tokens.
def _generate() -> VertexAPIData:
    return VertexAPIData(instance=TGIGenerateAPIData(prompt="one two three", max_tokens=8))


# A /vertex request wrapping a chat body with the user message "one two three", at most 8 tokens.
def _chat() -> VertexAPIData:
    return VertexAPIData(
        instance=ChatCompletionAPIData(messages=[ChatMessage(role="user", content="one two three")], max_tokens=8)
    )


# A 200 response whose JSON body is `body`.
def _response(body: Mapping[str, object]) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


# Counts whitespace-separated words, plus one special token unless add_special_tokens is False.
def _tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text, add_special_tokens=True: len(text.split()) + int(add_special_tokens)
    return tokenizer


# The type is vertex and the route is /vertex, whichever body is wrapped.
@pytest.mark.parametrize("data", [_generate(), _chat()], ids=["generate", "chat"])
def test_api_type_and_route(data: VertexAPIData) -> None:
    assert data.get_api_type() == APIType.Vertex
    assert data.get_route() == "/vertex"


# A generate instance -> one instance with inputs and parameters, and no other key around it.
async def test_generate_body_is_wrapped_in_instances() -> None:
    body = await _generate().to_request_body("m", 100, True, False)
    assert body == {"instances": [{"inputs": "one two three", "parameters": {"max_new_tokens": 8, "details": True}}]}


# A chat instance -> one instance with the chat body, stream false.
async def test_chat_body_is_wrapped_in_instances() -> None:
    body = await _chat().to_request_body("m", 100, False, False)
    messages = [{"role": "user", "content": "one two three"}]
    assert body == {"instances": [{"model": "m", "messages": messages, "max_tokens": 8, "ignore_eos": False, "stream": False}]}


# The requested length and ignore_eos are read from inside instances: 8 for both bodies. ignore_eos is None for
# generate, which never sends it, and true for chat.
@pytest.mark.parametrize("data, ignore_eos", [(_generate(), None), (_chat(), True)], ids=["generate", "chat"])
async def test_requested_options_are_read_from_the_instance(data: VertexAPIData, ignore_eos: bool | None) -> None:
    body = await data.to_request_body("m", 100, True, False)
    assert data.requested_max_tokens(body) == 8
    assert data.requested_ignore_eos(body) is ignore_eos


# A payload with no instances, an empty list, or an instance that is not an object -> no requested length.
@pytest.mark.parametrize("payload", [{}, {"instances": []}, {"instances": ["text"]}])
def test_requested_max_tokens_without_an_instance(payload: dict[str, object]) -> None:
    assert _generate().requested_max_tokens(payload) is None


# predictions ["four five"] -> 2 output tokens (no special token), 4 input tokens (3 words and the special one),
# and no server usage or stop reason, since /vertex sends neither.
@pytest.mark.parametrize("data", [_generate(), _chat()], ids=["generate", "chat"])
async def test_response_is_counted_from_its_text(data: VertexAPIData) -> None:
    info = await data.process_response(_response({"predictions": ["four five"]}), CONFIG, _tokenizer(), "adapter-a")

    assert info.request_metrics.text.input_tokens == 4
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage is None
    assert info.response_metrics.finish_reason is None
    assert info.lora_adapter == "adapter-a"


# A 200 with an error body -> InBandError.
async def test_error_body_is_a_failure() -> None:
    with pytest.raises(InBandError, match="Incomplete generation"):
        await _generate().process_response(_response({"error": "Incomplete generation"}), CONFIG, _tokenizer())


# No predictions, none for our one instance, two for it, or one that is not a string -> ValidationError.
@pytest.mark.parametrize(
    "body", [{}, {"predictions": []}, {"predictions": ["a", "b"]}, {"predictions": [{"generated_text": "a"}]}]
)
async def test_response_of_the_wrong_shape_is_a_failure(body: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="predictions"):
        await _generate().process_response(_response(body), CONFIG, _tokenizer())


# predictions [""] -> EmptyResponseError: no text and no usage leaves nothing to measure.
async def test_empty_prediction_is_a_failure() -> None:
    with pytest.raises(EmptyResponseError):
        await _generate().process_response(_response({"predictions": [""]}), CONFIG, _tokenizer())
