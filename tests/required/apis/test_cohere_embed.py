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
"""Unit tests for the request and response shape of Cohere's v2 embed API."""

from json import JSONDecodeError
from traceback import format_exception
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ContentTypeError

from inference_perf.apis import CohereEmbedAPIData, InferenceInfo, UnaryResponseMetrics
from inference_perf.apis.response_errors import InBandError, InvalidResponseError
from inference_perf.config import APIConfig, APIType, EmbeddingsConfig, EmbeddingsEncodingFormat


# Parses `body` as the 200 reply to a request with the texts "one two" and "three"; an exception is raised as the
# reply's JSON error. The tokenizer counts words, so the client's own count is 3.
async def _process(body: object) -> InferenceInfo:
    response = MagicMock()
    response.json = AsyncMock(side_effect=[body])
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text: len(text.split())
    data = CohereEmbedAPIData(texts=["one two", "three"])
    return await data.process_response(response, APIConfig(type=APIType.CohereEmbed), tokenizer)


# No options -> only model and texts, and one text is still a list. All options -> each under Cohere's own field name.
# The output limit of 128, ignore_eos and streaming are never sent: this API's max_tokens would cut the input.
@pytest.mark.parametrize(
    ("options", "extra"),
    [
        (None, {}),
        (
            EmbeddingsConfig(dimensions=128, encoding_format=EmbeddingsEncodingFormat.BASE64, input_type="search_query"),
            {"output_dimension": 128, "embedding_types": ["base64"], "input_type": "search_query"},
        ),
    ],
    ids=["default", "all options"],
)
async def test_request_body(options: EmbeddingsConfig | None, extra: dict[str, object]) -> None:
    data = CohereEmbedAPIData.from_texts(["hello"], options)
    assert (data.get_api_type(), data.get_route()) == (APIType.CohereEmbed, "/v2/embed")
    body = await data.to_request_body("m", max_tokens=128, ignore_eos=True, streaming=True)
    assert body == {"model": "m", "texts": ["hello"], **extra}


# No texts -> ValueError, because the server refuses an empty list.
def test_a_request_needs_a_text() -> None:
    with pytest.raises(ValueError, match="at least one text"):
        CohereEmbedAPIData.from_texts([], None)


# A server count of 7 or 0 is used and stored as the server's. Any other value -> the client count of 3, and no
# server usage, so the report does not show it as measured by the server.
@pytest.mark.parametrize(
    ("meta", "server_count"),
    [
        ({"billed_units": {"input_tokens": 7}}, 7),
        ({"billed_units": {"input_tokens": 0}}, 0),
        ({"billed_units": {"input_tokens": -1}}, None),
        ({"billed_units": {"input_tokens": True}}, None),
        ({"billed_units": {"input_tokens": 7.0}}, None),
        ({"billed_units": {"input_tokens": "7"}}, None),
        ({"billed_units": {"input_tokens": {"total": 7}}}, None),
        ({"billed_units": {"input_tokens": None}}, None),
        ({"billed_units": {}}, None),
        ({"billed_units": [7]}, None),
        ({}, None),
        ([7], None),
        (None, None),
    ],
)
async def test_input_token_count(meta: object, server_count: int | None) -> None:
    info = await _process({"embeddings": {"float": [[0.1], [0.2]]}, "meta": meta})
    assert info.request_metrics.text.input_tokens == (3 if server_count is None else server_count)
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 0
    assert info.response_metrics.server_usage == (None if server_count is None else {"prompt_tokens": server_count})


# Two texts were sent, so a 200 with anything but two embeddings in one list is a failure. The message holds no reply data.
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"embeddings": None},
        {"embeddings": {}},
        {"embeddings": {"float": []}},
        {"embeddings": {"float": [[0.1]]}},
        {"embeddings": {"float": "ab"}},
        {"embeddings": [[0.1], [0.2]]},
        ["secret"],
        "secret",
        None,
    ],
)
async def test_a_200_without_one_embedding_per_text_is_a_failure(body: object) -> None:
    with pytest.raises(InvalidResponseError) as raised:
        await _process(body)
    assert str(raised.value) == "200 response without one embedding per text"


# A 200 that is an error body, or is not JSON -> a failure with a fixed reason. "secret" from the reply is in no message.
@pytest.mark.parametrize(
    ("body", "error", "reason"),
    [
        ({"error": {"message": "secret"}}, InBandError, "200 response with an error body"),
        (JSONDecodeError("Expecting value", "secret", 0), InvalidResponseError, "200 response that is not JSON"),
        (ContentTypeError(MagicMock(), (), message="secret"), InvalidResponseError, "200 response that is not JSON"),
    ],
    ids=["error body", "malformed", "not a JSON content type"],
)
async def test_an_unusable_200_is_a_failure(body: object, error: type[InvalidResponseError], reason: str) -> None:
    with pytest.raises(error) as raised:
        await _process(body)
    assert str(raised.value) == reason
    assert "secret" not in "".join(format_exception(raised.value))
