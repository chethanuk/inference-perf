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
"""Unit tests for the KServe v2 infer route: the path, the request body and the response parse."""

from typing import Dict, List, Mapping, Optional, Sequence
from unittest.mock import AsyncMock, MagicMock

import pytest

from inference_perf.apis import KServeV2InferAPIData, UnaryResponseMetrics
from inference_perf.apis.response_errors import InBandError, InvalidResponseError
from inference_perf.config import APIConfig, APIType, KServeV2InferConfig, KServeV2InferDatatype
from inference_perf.payloads import RequestBody

CONFIG = APIConfig(type=APIType.KServeV2Infer)


# A unary response whose JSON body is `body`.
def _unary(body: object) -> MagicMock:
    response = MagicMock()
    response.json = AsyncMock(return_value=body)
    return response


# Counts whitespace-separated words, plus one special token unless told not to: "a b c" -> 4, or 3 without it.
def _tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens = lambda text, add_special_tokens=True: len(text.split()) + int(add_special_tokens)
    return tokenizer


# TGI's output tensor for `text`: the UTF-8 bytes as integers, shape [1, byte count].
def _tensor(text: str, name: str = "output") -> Dict[str, object]:
    return {**_raw_tensor(list(text.encode())), "name": name}


# The output tensor "output" with these values as its data, and the shape that fits their number.
def _raw_tensor(values: Sequence[object]) -> Dict[str, object]:
    return {"name": "output", "shape": [1, len(values)], "datatype": "BYTES", "data": values}


# An infer reply to request "r1" that holds `outputs`.
def _reply(*outputs: object) -> Dict[str, object]:
    return {"id": "r1", "outputs": list(outputs)}


# A request for prompt "x y z" with id "r1", the id `_reply` answers.
def _request(options: Optional[KServeV2InferConfig] = None) -> KServeV2InferAPIData:
    return KServeV2InferAPIData(prompt="x y z", options=options or KServeV2InferConfig(), request_id="r1")


# The body `data` builds for model "m" with a default of 16 max tokens.
async def _body(data: KServeV2InferAPIData) -> RequestBody:
    return await data.to_request_body("m", 16, ignore_eos=True, streaming=False)


# Model "org/my model" -> one path segment, slash and space escaped, in the version 1 infer route.
async def test_api_type_and_route() -> None:
    data = KServeV2InferAPIData(prompt="hi")
    assert data.get_api_type() == APIType.KServeV2Infer

    await data.to_request_body("org/my model", 16, ignore_eos=True, streaming=False)

    assert data.get_route() == "/v2/models/org%2Fmy%20model/versions/1/infer"


# Prompt "hé" (3 UTF-8 bytes: 104, 195, 169) -> one BYTES tensor "input" of shape [1, 3], the output tensor "output",
# max_new_tokens from the client's default 16, a non-empty id, and no other key.
async def test_request_body() -> None:
    body = await _body(KServeV2InferAPIData(prompt="hé"))

    assert isinstance(body["id"], str) and body["id"]
    assert {key: value for key, value in body.items() if key != "id"} == {
        "parameters": {"max_new_tokens": 16},
        "inputs": [{"name": "input", "shape": [1, 3], "datatype": "BYTES", "data": [104, 195, 169]}],
        "outputs": [{"name": "output"}],
    }


# Two requests -> two different ids.
async def test_request_ids_differ() -> None:
    first, second = [await _body(KServeV2InferAPIData(prompt="hi")) for _ in range(2)]
    assert first["id"] != second["id"]


# Options input_name "prompt", output_name "text", datatype UINT8 -> those names and type; the data is unchanged.
async def test_request_body_with_options() -> None:
    options = KServeV2InferConfig(input_name="prompt", output_name="text", datatype=KServeV2InferDatatype.UINT8)

    body = await _body(KServeV2InferAPIData(prompt="hi", options=options))

    assert body["inputs"] == [{"name": "prompt", "shape": [1, 2], "datatype": "UINT8", "data": [104, 105]}]
    assert body["outputs"] == [{"name": "text"}]


# A request with its own max_tokens of 5 -> max_new_tokens 5, not the client's default 16.
async def test_request_max_tokens_wins_over_the_default() -> None:
    body = await _body(KServeV2InferAPIData(prompt="hi", max_tokens=5))
    assert body["parameters"] == {"max_new_tokens": 5}


# A built body -> the max_new_tokens it asks for.
async def test_requested_max_tokens() -> None:
    data = KServeV2InferAPIData(prompt="hi", max_tokens=5)
    assert data.requested_max_tokens(await _body(data)) == 5


# No parameters, parameters that are not an object, a missing, string or boolean max_new_tokens -> None.
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"parameters": "x"},
        {"parameters": {}},
        {"parameters": {"max_new_tokens": "5"}},
        {"parameters": {"max_new_tokens": True}},
    ],
)
def test_requested_max_tokens_without_an_int(payload: Mapping[str, object]) -> None:
    assert KServeV2InferAPIData(prompt="hi").requested_max_tokens(payload) is None


# Reply " café au" to prompt "x y z" -> that text, 2 output tokens, 4 prompt tokens (3 words and the special token),
# and no server counts or stop reason: the route reports neither.
async def test_response() -> None:
    data = _request()

    info = await data.process_response(_unary(_reply(_tensor(" café au"))), CONFIG, _tokenizer())

    assert data.model_response == " café au"
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 2
    assert info.response_metrics.server_usage is None
    assert info.response_metrics.finish_reason is None
    assert info.input_tokens == 4


# Tensors "other" ("no") and "text" ("yes yes"), output_name "text" -> "yes yes", whatever the order.
async def test_response_tensor_is_found_by_name() -> None:
    data = _request(KServeV2InferConfig(output_name="text"))

    await data.process_response(_unary(_reply(_tensor("no", "other"), _tensor("yes yes", "text"))), CONFIG, _tokenizer())

    assert data.model_response == "yes yes"


# A replacement character that TGI itself wrote, as its 3 UTF-8 bytes -> kept as text, not a failure.
async def test_response_with_a_replacement_character() -> None:
    data = _request()

    await data.process_response(_unary(_reply(_raw_tensor([97, 239, 191, 189]))), CONFIG, _tokenizer())

    assert data.model_response == "a\ufffd"


# An output tensor of 0 bytes, TGI's reply when the first token is the end-of-sequence token -> a success of 0 tokens.
async def test_empty_generation_is_a_success() -> None:
    data = _request()

    info = await data.process_response(_unary(_reply(_tensor(""))), CONFIG, _tokenizer())

    assert data.model_response == ""
    assert isinstance(info.response_metrics, UnaryResponseMetrics)
    assert info.response_metrics.output_tokens == 0


# Datatype UINT8, the other label for bytes -> the text is read.
async def test_response_datatype_uint8() -> None:
    data = _request()

    await data.process_response(_unary(_reply({**_tensor("hi"), "datatype": "UINT8"})), CONFIG, _tokenizer())

    assert data.model_response == "hi"


NO_TENSOR = "no output tensor named 'output'"
TWO_TENSORS = "more than one output tensor named 'output'"
SHAPE = "does not have the shape"
UTF8 = "is not valid UTF-8"
DATATYPE = "does not have a byte datatype"
ID = "does not have the id of its request"
OUTPUTS: List[object] = [_tensor("hi")]


# A 200 that is not a readable reply to this request -> InvalidResponseError that says what is wrong, never a success.
@pytest.mark.parametrize(
    "body, message",
    [
        pytest.param([], NO_TENSOR, id="not an object"),
        pytest.param({"id": "r1"}, NO_TENSOR, id="no outputs"),
        pytest.param({"id": "r1", "outputs": "output"}, NO_TENSOR, id="outputs not a list"),
        pytest.param(_reply("output"), NO_TENSOR, id="tensor not an object"),
        pytest.param(_reply(_tensor("hi", "other")), NO_TENSOR, id="other tensor"),
        pytest.param(_reply(_tensor("a"), _tensor("b")), TWO_TENSORS, id="two tensors of the name"),
        pytest.param(_reply({"name": "output"}, _tensor("a")), TWO_TENSORS, id="unreadable tensor, then a good one"),
        pytest.param(_reply(_tensor("a"), {"name": "output"}), TWO_TENSORS, id="good tensor, then an unreadable one"),
        pytest.param(_reply({**_tensor("hi"), "datatype": "FP32"}), DATATYPE, id="float tensor"),
        pytest.param(_reply({"name": "output", "shape": [1, 1], "data": [104]}), DATATYPE, id="no datatype"),
        pytest.param(_reply({"name": "output", "datatype": "BYTES"}), "no data list", id="no data"),
        pytest.param(_reply({**_tensor("hi"), "data": "hi"}), "no data list", id="data is a string"),
        pytest.param(_reply(_raw_tensor([104, "i"])), "not bytes", id="a string value"),
        pytest.param(_reply(_raw_tensor([[104, 105]])), "not bytes", id="nested data"),
        pytest.param(_reply(_raw_tensor([104, True])), "not bytes", id="a boolean value"),
        pytest.param(_reply(_raw_tensor([104, -1])), "not bytes", id="-1"),
        pytest.param(_reply(_raw_tensor([104, 256])), "not bytes", id="256"),
        pytest.param(_reply({"name": "output", "datatype": "BYTES", "data": [104]}), SHAPE, id="no shape"),
        pytest.param(_reply({**_tensor("hi"), "shape": [1, 3]}), SHAPE, id="a byte is missing"),
        pytest.param(_reply({**_tensor("hi"), "shape": [2]}), SHAPE, id="shape without the batch size"),
        pytest.param(_reply({**_tensor("hi"), "shape": [2, 2]}), SHAPE, id="a batch of two"),
        pytest.param(_reply({**_tensor(""), "shape": [1, 9]}), SHAPE, id="all bytes are missing"),
        pytest.param(_reply(_raw_tensor([97, 195])), UTF8, id="cut inside a character"),
        pytest.param(_reply(_raw_tensor([255])), UTF8, id="a byte UTF-8 never uses"),
        pytest.param({"id": "r2", "outputs": OUTPUTS}, ID, id="reply to another request"),
        pytest.param({"outputs": OUTPUTS}, ID, id="no id"),
    ],
)
async def test_unreadable_response_is_an_error(body: object, message: str) -> None:
    with pytest.raises(InvalidResponseError, match=message):
        await _request().process_response(_unary(body), CONFIG, _tokenizer())


# A 200 whose body is TGI's error shape {"error": "...", "error_type": "..."} -> InBandError.
async def test_error_payload_is_an_error() -> None:
    body = {"error": "Incomplete generation", "error_type": "Incomplete generation"}
    with pytest.raises(InBandError, match="Incomplete generation"):
        await _request().process_response(_unary(body), CONFIG, _tokenizer())


# A request sent for LoRA adapter "a", or for none -> the result names it, or None.
@pytest.mark.parametrize("adapter", ["a", None])
async def test_lora_adapter_is_recorded(adapter: Optional[str]) -> None:
    info = await _request().process_response(_unary(_reply(_tensor("hi"))), CONFIG, _tokenizer(), lora_adapter=adapter)
    assert info.lora_adapter == adapter
