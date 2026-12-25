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
"""TGI client subclass tests: BackendClientSuite run against a transcription of
TGI's wire format (system_fingerprint, empty request ids, role repeated in every
streaming delta, flat {"error", "error_type"} body at 422)."""

import json
from typing import Optional
from unittest.mock import MagicMock, patch
from urllib.parse import quote

import pytest
from backend_client_suite import (
    BASE_URI,
    CHAT_TEXT,
    COMPLETION_PROMPT,
    COMPLETION_TEXT,
    MODEL,
    Backend,
    BackendClientSuite,
    FakeStreamingResponse,
    FakeUnaryResponse,
    StubTokenizer,
    make_client,
    make_session,
    recorded_metric,
)

from inference_perf.apis import KServeV2InferAPIData, StreamedResponseMetrics, TGIGenerateAPIData
from inference_perf.client.modelserver.tgi_client import TGImodelServerClient
from inference_perf.config import APIConfig, APIType
from inference_perf.reportgen.base import make_concise_label

BACKEND = Backend(
    client_cls=TGImodelServerClient,
    completion_response={
        "object": "text_completion",
        "id": "",
        "created": 1750000000,
        "model": MODEL,
        "system_fingerprint": "3.3.4-native",
        "choices": [{"index": 0, "text": COMPLETION_TEXT, "logprobs": None, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15},
    },
    chat_response={
        "object": "chat.completion",
        "id": "",
        "created": 1750000000,
        "model": MODEL,
        "system_fingerprint": "3.3.4-native",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": CHAT_TEXT}, "logprobs": None, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
    },
    completion_stream=[
        {
            "object": "text_completion",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [{"index": 0, "text": " Paris,", "logprobs": None, "finish_reason": None}],
            "usage": None,
        },
        {
            "object": "text_completion",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [{"index": 0, "text": " the capital", "logprobs": None, "finish_reason": None}],
            "usage": None,
        },
        {
            "object": "text_completion",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [{"index": 0, "text": " of France.", "logprobs": None, "finish_reason": "length"}],
            "usage": None,
        },
        {
            "object": "text_completion",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [],
            "usage": {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15},
        },
    ],
    chat_stream=[
        {
            "object": "chat.completion.chunk",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": None, "finish_reason": None}],
            "usage": None,
        },
        {
            "object": "chat.completion.chunk",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": "The capital"}, "logprobs": None, "finish_reason": None}
            ],
            "usage": None,
        },
        {
            "object": "chat.completion.chunk",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": " of France"}, "logprobs": None, "finish_reason": None}
            ],
            "usage": None,
        },
        {
            "object": "chat.completion.chunk",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": " is Paris."},
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": None,
        },
        {
            "object": "chat.completion.chunk",
            "id": "",
            "created": 1750000000,
            "model": MODEL,
            "system_fingerprint": "3.3.4-native",
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
        },
    ],
    error_status=422,
    error_response={
        "error": "Input validation error: `inputs` tokens + `max_new_tokens` must be <= 4096. "
        "Given: 4031 `inputs` tokens and 200 `max_new_tokens`",
        "error_type": "validation",
    },
    models_response={
        "object": "list",
        "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "meta-llama"}],
    },
    expected_supported_apis=[APIType.Completion, APIType.Chat, APIType.TGIGenerate, APIType.KServeV2Infer],
    expected_metric_filters=[],
    queue_metric_name="tgi_queue_size",
)


# COMPLETION_TEXT as the 8 tokens TGI generates for it, the last the special EOS, written from TGI's router
# (router/src/lib.rs: Token, StreamResponse, StreamDetails, Details).
GENERATE_TOKENS = [
    {"id": token_id, "text": text, "logprob": -0.5, "special": text == "</s>"}
    for token_id, text in [
        (12366, " Paris"),
        (11, ","),
        (279, " the"),
        (6864, " capital"),
        (315, " of"),
        (9822, " France"),
        (13, "."),
        (2, "</s>"),
    ]
]
GENERATE_DETAILS = {"finish_reason": "eos_token", "generated_tokens": 8, "seed": None}


# /generate_stream's body for GENERATE_TOKENS: one `data: ` event per token, details on the last, no [DONE].
def generate_stream() -> bytes:
    events = []
    for i, token in enumerate(GENERATE_TOKENS):
        last = i == len(GENERATE_TOKENS) - 1
        event = {
            "index": i + 1,
            "token": token,
            "generated_text": COMPLETION_TEXT if last else None,
            "details": {**GENERATE_DETAILS, "input_length": 7} if last else None,
        }
        events.append("data: " + json.dumps(event) + "\n\n")
    return "".join(events).encode()


class TestTGIClient(BackendClientSuite):
    backend = BACKEND

    # Prompt "The capital of France is", unary -> POST /generate with inputs + parameters and no model field;
    # 7 prompt tokens from the x-prompt-tokens header (not the stub tokenizer's 5), the text's 5 words as the
    # output length, and details' 8 generated tokens as the server's count.
    @pytest.mark.asyncio
    async def test_generate_request(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.TGIGenerate, streaming=False))
        body = {"generated_text": COMPLETION_TEXT, "details": {**GENERATE_DETAILS, "prefill": [], "tokens": GENERATE_TOKENS}}
        response = FakeUnaryResponse(json.dumps(body))
        response.headers["x-prompt-tokens"] = "7"
        session = await make_session(client, response)

        await session.process_request(TGIGenerateAPIData(prompt=COMPLETION_PROMPT), stage_id=0, scheduled_time=0.0)

        assert isinstance(session.session, MagicMock)
        call = session.session.post.call_args
        assert call.args[0] == f"{BASE_URI}/generate"
        assert json.loads(call.kwargs["data"]) == {
            "inputs": COMPLETION_PROMPT,
            "parameters": {"max_new_tokens": client.max_completion_tokens, "details": True},
        }
        metric = recorded_metric(client)
        assert metric.error is None
        assert metric.info.request_metrics.text.input_tokens == 7
        assert metric.info.response_metrics.output_tokens == 5
        assert metric.info.response_metrics.server_usage == {"prompt_tokens": 7, "completion_tokens": 8}
        assert metric.info.response_metrics.finish_reason == "eos_token"

    # The same generation streamed -> POST /generate_stream; 8 token events, the EOS included, give 8 token
    # times, the text's 5 words the output length; 7 prompt and 8 completion tokens from the last event's details.
    @pytest.mark.asyncio
    async def test_generate_streaming_request(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.TGIGenerate, streaming=True))
        session = await make_session(client, FakeStreamingResponse([generate_stream()]))

        await session.process_request(TGIGenerateAPIData(prompt=COMPLETION_PROMPT), stage_id=0, scheduled_time=0.0)

        assert isinstance(session.session, MagicMock)
        call = session.session.post.call_args
        assert call.args[0] == f"{BASE_URI}/generate_stream"
        metric = recorded_metric(client)
        assert metric.error is None
        assert isinstance(metric.info.response_metrics, StreamedResponseMetrics)
        assert metric.info.request_metrics.text.input_tokens == 7
        assert metric.info.response_metrics.output_tokens == 5
        assert len(metric.info.response_metrics.output_token_times) == 8
        assert metric.info.response_metrics.server_usage == {"prompt_tokens": 7, "completion_tokens": 8}

    # A cap of 7 on the request, and a 2-word reply -> POST to the infer route of the served model with max_new_tokens 7,
    # not the client's default; reported as a cap of 7 and 2 output tokens, with no server counts.
    @pytest.mark.asyncio
    async def test_kserve_v2_infer_request(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.KServeV2Infer))
        assert client.max_completion_tokens != 7
        raw = list(b" Paris, France")
        output = {"name": "output", "shape": [1, len(raw)], "datatype": "BYTES", "data": raw}
        session = await make_session(client, FakeUnaryResponse(json.dumps({"id": "r1", "outputs": [output]})))
        data = KServeV2InferAPIData(prompt=COMPLETION_PROMPT, max_tokens=7, request_id="r1")

        await session.process_request(data, stage_id=0, scheduled_time=0.0)

        assert isinstance(session.session, MagicMock)
        call = session.session.post.call_args
        assert call.args[0] == f"{BASE_URI}/v2/models/{quote(MODEL, safe='')}/versions/1/infer"
        assert json.loads(call.kwargs["data"])["parameters"] == {"max_new_tokens": 7}
        metric = recorded_metric(client)
        assert metric.error is None
        assert metric.max_tokens == 7
        assert metric.info.response_metrics.output_tokens == 2
        assert metric.info.response_metrics.server_usage is None

    # A 404, the answer of a TGI built without its kserve feature -> a failed request that names the status.
    @pytest.mark.asyncio
    async def test_kserve_v2_infer_route_missing(self) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.KServeV2Infer))
        session = await make_session(client, FakeUnaryResponse("404: Not Found", status=404))

        await session.process_request(KServeV2InferAPIData(prompt="hi"), stage_id=0, scheduled_time=0.0)

        error = recorded_metric(client).error
        assert error is not None
        assert error.error_type == "HTTP Error 404"

    # A reply whose id or datatype is "connect timeout" -> labelled an invalid response in the report, not a timeout or a
    # connection error: the label comes from words in the error message.
    @pytest.mark.asyncio
    @pytest.mark.parametrize("reply_id, datatype", [("connect timeout", "BYTES"), ("r1", "connect timeout")])
    async def test_kserve_v2_infer_failure_label(self, reply_id: str, datatype: str) -> None:
        client = make_client(self.backend, APIConfig(type=APIType.KServeV2Infer))
        output = {"name": "output", "shape": [1, 1], "datatype": datatype, "data": [97]}
        session = await make_session(client, FakeUnaryResponse(json.dumps({"id": reply_id, "outputs": [output]})))

        await session.process_request(KServeV2InferAPIData(prompt="hi", request_id="r1"), stage_id=0, scheduled_time=0.0)

        error = recorded_metric(client).error
        assert error is not None
        assert make_concise_label(error.error_type, error.error_msg) == "invalidresponseerror"


# server.ignore_eos is true by default. With api.type tgi_generate or kserve_v2_infer -> one startup warning that TGI
# cannot generate past the EOS; with completion (TGI's OpenAI route takes ignore_eos) -> none.
@pytest.mark.parametrize(
    "api_type, warned", [(APIType.TGIGenerate, True), (APIType.KServeV2Infer, True), (APIType.Completion, False)]
)
def test_ignore_eos_warning_for_tgi_generate(api_type: APIType, warned: bool, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="inference_perf.client.modelserver.tgi_client"):
        make_client(BACKEND, APIConfig(type=api_type))

    assert any("has no option to generate past" in r.getMessage() for r in caplog.records) is warned


# A client with ignore_eos off, for kserve_v2_infer by default. With no model name, it takes `served`, the one
# /v1/models lists.
def _infer_client(
    model_name: Optional[str] = MODEL, served: str = MODEL, api_type: APIType = APIType.KServeV2Infer
) -> TGImodelServerClient:
    openai_client = "inference_perf.client.modelserver.openai_client"
    with (
        patch(f"{openai_client}.CustomTokenizer", StubTokenizer),
        patch(f"{openai_client}.openAIModelServerClient.wait_until_ready"),
        patch(f"{openai_client}.openAIModelServerClient.get_supported_models", return_value=[{"id": served}]),
    ):
        return TGImodelServerClient(
            metrics_collector=MagicMock(),
            api_config=APIConfig(type=api_type),
            uri=BASE_URI,
            model_name=model_name,
            tokenizer_config=None,
            max_tcp_connections=1,
            additional_filters=[],
            ignore_eos=False,
        )


# server.ignore_eos false with api.type kserve_v2_infer -> no warning.
def test_no_ignore_eos_warning_when_it_is_off(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="inference_perf.client.modelserver.tgi_client"):
        _infer_client()

    assert not any("has no option to generate past" in r.getMessage() for r in caplog.records)


# No server.model_name, and /v1/models lists a name that is no usable path segment -> refused at startup.
@pytest.mark.parametrize("served", ["", ".", ".."])
def test_kserve_v2_infer_refuses_a_served_name_it_cannot_route(served: str) -> None:
    with pytest.raises(ValueError, match="cannot be used in the path of api.type 'kserve_v2_infer'"):
        _infer_client(model_name=None, served=served)


# No server.model_name, and /v1/models lists "org/model" -> used as it is.
def test_kserve_v2_infer_takes_the_served_name() -> None:
    assert _infer_client(model_name=None, served="org/model").model_name == "org/model"


# The same served name "." with api.type completion, which has no model name in its path -> still accepted.
def test_other_api_types_take_any_served_name() -> None:
    assert _infer_client(model_name=None, served=".", api_type=APIType.Completion).model_name == "."
