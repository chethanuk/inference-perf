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
"""Request and response shape of Cohere's v2 embed API, which vLLM serves at /v2/embed."""

from typing import List, Optional

from aiohttp import ClientResponse, ContentTypeError
from inference_perf.apis import InferenceAPIData, InferenceInfo, UnaryResponseMetrics
from inference_perf.apis.response_errors import InBandError, InvalidResponseError, in_band_error
from inference_perf.config import APIConfig, APIType, EmbeddingsConfig, EmbeddingsEncodingFormat
from inference_perf.payloads import RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer


def _billed_input_tokens(data: dict[str, object]) -> Optional[int]:
    """The server's input token count, `meta.billed_units.input_tokens`, or None if it is missing or not a count."""
    meta = data.get("meta")
    billed_units = meta.get("billed_units") if isinstance(meta, dict) else None
    count = billed_units.get("input_tokens") if isinstance(billed_units, dict) else None
    return count if isinstance(count, int) and not isinstance(count, bool) and count >= 0 else None


class CohereEmbedAPIData(InferenceAPIData):
    # The strings embedded in one request. The API takes a list even for one string.
    texts: List[str]
    # None leaves these out of the request so the server uses its defaults.
    dimensions: Optional[int] = None
    encoding_format: Optional[EmbeddingsEncodingFormat] = None
    input_type: Optional[str] = None

    @classmethod
    def from_texts(cls, texts: List[str], options: Optional[EmbeddingsConfig]) -> "CohereEmbedAPIData":
        """Build a request for `texts` with the configured options."""
        if not texts:
            raise ValueError("an embed request needs at least one text")
        options = options or EmbeddingsConfig()
        return cls(
            texts=texts,
            dimensions=options.dimensions,
            encoding_format=options.encoding_format,
            input_type=options.input_type,
        )

    def get_api_type(self) -> APIType:
        return APIType.CohereEmbed

    def get_route(self) -> str:
        return "/v2/embed"

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        # max_tokens, ignore_eos and streaming only apply to generation. This API's own
        # `max_tokens` limits the input, so sending the output limit would cut the texts.
        return {
            "model": effective_model_name,
            "texts": self.texts,
            **({"input_type": self.input_type} if self.input_type is not None else {}),
            **({"output_dimension": self.dimensions} if self.dimensions is not None else {}),
            **({"embedding_types": [self.encoding_format.value]} if self.encoding_format is not None else {}),
        }

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        # A failure has a fixed reason, never text from the reply: a server can quote the request in its errors.
        try:
            data = await response.json()
        except (ValueError, ContentTypeError):
            raise InvalidResponseError("200 response that is not JSON") from None
        if in_band_error(data) is not None:
            raise InBandError("200 response with an error body")
        # `embeddings` holds one list per embedding type, with one entry per text. At most one type is requested.
        # Anything else is a failed request, including no entries, because a request always has a text.
        embeddings = data.get("embeddings") if isinstance(data, dict) else None
        lists = [v for v in embeddings.values() if isinstance(v, list)] if isinstance(embeddings, dict) else []
        if not any(len(vectors) == len(self.texts) for vectors in lists):
            raise InvalidResponseError("200 response without one embedding per text")
        # The reply has no `usage`. Its count is stored under the key the reports read.
        input_tokens = _billed_input_tokens(data)
        server_usage = None if input_tokens is None else {"prompt_tokens": input_tokens}
        if input_tokens is None:
            input_tokens = sum(tokenizer.count_tokens(text) for text in self.texts)
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=input_tokens)),
            response_metrics=UnaryResponseMetrics(output_tokens=0, server_usage=server_usage),
            lora_adapter=lora_adapter,
        )
