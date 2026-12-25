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
"""TGI's /vertex route, which wraps another API's request body (#969).

The request is ``{"instances": [<body>]}``, where the body is that of ``tgi_generate``
or ``chat``. Each request carries one instance, so one generation is measured per
request. The response is ``{"predictions": ["<text>"]}``: it has no token counts and no
stop reason, and it is never streamed.
"""

from typing import List, Mapping, Optional, Union

from aiohttp import ClientResponse
from pydantic import BaseModel, Field

from inference_perf.apis import InferenceAPIData, InferenceInfo, UnaryResponseMetrics
from inference_perf.apis.chat import ChatCompletionAPIData
from inference_perf.apis.response_errors import EmptyResponseError, InBandError, in_band_error
from inference_perf.apis.tgi_generate import TGIGenerateAPIData
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class VertexResponse(BaseModel):
    # One generated text per instance sent.
    predictions: List[str] = Field(min_length=1, max_length=1)


def _wrapped_body(payload: Mapping[str, object]) -> Mapping[str, object]:
    """The body inside ``instances``, or an empty one when there is none."""
    instances = payload.get("instances")
    body = instances[0] if isinstance(instances, list) and instances else None
    return body if isinstance(body, Mapping) else {}


class VertexAPIData(InferenceAPIData):
    # The request to wrap. It builds its own body and counts its own prompt.
    instance: Union[TGIGenerateAPIData, ChatCompletionAPIData]

    def get_api_type(self) -> APIType:
        return APIType.Vertex

    def get_route(self) -> str:
        return "/vertex"

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        # /vertex answers once, so the wrapped body is always the unary one.
        return {"instances": [await self.instance.to_request_body(effective_model_name, max_tokens, ignore_eos, False)]}

    def requested_max_tokens(self, payload: Mapping[str, object]) -> Optional[int]:
        return self.instance.requested_max_tokens(_wrapped_body(payload))

    def requested_ignore_eos(self, payload: Mapping[str, object]) -> Optional[bool]:
        return self.instance.requested_ignore_eos(_wrapped_body(payload))

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        data = await response.json()
        # A 200 whose body is an error payload is that error, not a success.
        if (error_payload := in_band_error(data)) is not None:
            raise InBandError(error_payload)
        text = VertexResponse.model_validate(data).predictions[0]
        if not text:
            raise EmptyResponseError()
        # The response has no usage, so both lengths are counted here.
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=self.instance._resolve_prompt_tokens(None, tokenizer))),
            response_metrics=UnaryResponseMetrics(output_tokens=tokenizer.count_tokens(text, add_special_tokens=False)),
            lora_adapter=lora_adapter,
        )
