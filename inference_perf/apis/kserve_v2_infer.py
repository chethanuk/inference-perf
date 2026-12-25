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
"""The KServe v2 (Open Inference Protocol) infer route, as TGI serves it.

A TGI built with its ``kserve`` feature answers
``POST /v2/models/{name}/versions/{version}/infer``. The prompt is one named
input tensor whose data is the prompt's UTF-8 bytes, one integer per byte, and
the generated text comes back the same way in the output tensor the request
names. TGI reads neither path value and serves the model it was started with.

The response carries no token counts and no finish reason, so both lengths are
the tokenizer's counts of the text. An output tensor of no bytes is a generation
that stopped at once on the end-of-sequence token: a success of 0 tokens.
"""

from typing import List, Mapping, Optional
from urllib.parse import quote
from uuid import uuid4

from aiohttp import ClientResponse
from pydantic import Field

from inference_perf.apis import InferenceAPIData, InferenceInfo, UnaryResponseMetrics
from inference_perf.apis.response_errors import InBandError, InvalidResponseError, in_band_error
from inference_perf.config import APIConfig, APIType, KServeV2InferConfig, KServeV2InferDatatype
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer

_BYTE_DATATYPES = tuple(datatype.value for datatype in KServeV2InferDatatype)


def read_text_tensor(data: object, name: str) -> str:
    """The text of the output tensor called ``name`` in an infer response.

    Raises InvalidResponseError unless exactly one tensor has the name and it holds UTF-8 bytes in the shape
    ``[1, byte count]``. The messages quote nothing from the response: reports label a failure by the words in it.
    """
    outputs = data.get("outputs") if isinstance(data, dict) else None
    tensors = [t for t in outputs if isinstance(t, dict) and t.get("name") == name] if isinstance(outputs, list) else []
    if not tensors:
        raise InvalidResponseError(f"infer response has no output tensor named '{name}'")
    if len(tensors) > 1:
        raise InvalidResponseError(f"infer response has more than one output tensor named '{name}'")
    tensor = tensors[0]
    if tensor.get("datatype") not in _BYTE_DATATYPES:
        raise InvalidResponseError(f"output tensor '{name}' does not have a byte datatype")
    values = tensor.get("data")
    if not isinstance(values, list):
        raise InvalidResponseError(f"output tensor '{name}' has no data list")
    raw: List[int] = [v for v in values if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255]
    if len(raw) != len(values):
        raise InvalidResponseError(f"output tensor '{name}' holds values that are not bytes (0-255)")
    if tensor.get("shape") != [1, len(raw)]:
        raise InvalidResponseError(f"output tensor '{name}' does not have the shape [1, number of bytes]")
    try:
        return bytes(raw).decode("utf-8")
    except UnicodeDecodeError as e:
        raise InvalidResponseError(f"output tensor '{name}' is not valid UTF-8") from e


class KServeV2InferAPIData(InferenceAPIData):
    prompt: str
    max_tokens: int = 0
    model_response: str = ""
    options: KServeV2InferConfig = Field(default_factory=KServeV2InferConfig)
    # The model in the route. Set when the body is built, which the client does before it asks for the route.
    model_name: str = "model"
    # TGI answers with the id of the request.
    request_id: str = Field(default_factory=lambda: uuid4().hex)

    def get_api_type(self) -> APIType:
        return APIType.KServeV2Infer

    def get_route(self) -> str:
        # A model name can hold slashes ("org/model") and is one path segment here.
        return f"/v2/models/{quote(self.model_name, safe='')}/versions/1/infer"

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        # TGI has no ignore_eos, so a response can stop at EOS before max_new_tokens.
        if self.max_tokens == 0:
            self.max_tokens = max_tokens
        self.model_name = effective_model_name
        data = list(self.prompt.encode("utf-8"))
        return {
            "id": self.request_id,
            "parameters": {"max_new_tokens": self.max_tokens},
            "inputs": [
                {
                    "name": self.options.input_name,
                    "shape": [1, len(data)],
                    "datatype": self.options.datatype.value,
                    "data": data,
                }
            ],
            "outputs": [{"name": self.options.output_name}],
        }

    def requested_max_tokens(self, payload: Mapping[str, object]) -> Optional[int]:
        parameters = payload.get("parameters")
        if not isinstance(parameters, Mapping):
            return None
        value = parameters.get("max_new_tokens")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        data = await response.json()
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(data)) is not None:
            raise InBandError(error_payload)
        output_text = read_text_tensor(data, self.options.output_name)
        if data.get("id") != self.request_id:
            raise InvalidResponseError("infer response does not have the id of its request")
        self.model_response = output_text
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=tokenizer.count_tokens(self.prompt))),
            response_metrics=UnaryResponseMetrics(output_tokens=tokenizer.count_tokens(output_text, add_special_tokens=False)),
            lora_adapter=lora_adapter,
        )
