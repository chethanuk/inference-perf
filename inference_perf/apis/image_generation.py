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
"""SGLang's /v1/images/generations route, with the images returned as base64.

A request carries one text prompt. Each image that comes back is measured
(encoded bytes, and pixels and aspect ratio from its header) and then dropped.
No text is generated, so there is no time to first token or per output token.
"""

import base64
import binascii
import io
from typing import Dict, List, Optional

from aiohttp import ClientResponse
from PIL import Image as PILImage

from inference_perf.apis import InferenceAPIData, InferenceInfo, UnaryResponseMetrics
from inference_perf.apis.response_errors import InBandError, InvalidResponseError, in_band_error
from inference_perf.config import APIConfig, APIType
from inference_perf.payloads import Image, Images, RequestBody, RequestMetrics, Text
from inference_perf.utils.custom_tokenizer import CustomTokenizer


def _measure_image(entry: object, index: int) -> Image:
    """Size of one ``data`` entry. Raises if it holds no decodable base64 image.

    The error names the entry's position, never its content, which can be
    megabytes of base64 or a signed URL.
    """
    encoded = entry.get("b64_json") if isinstance(entry, dict) else None
    if not isinstance(encoded, str) or not encoded:
        raise InvalidResponseError(f"200 response with no b64_json in data[{index}]")
    try:
        image = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise InvalidResponseError(f"200 response with invalid base64 in data[{index}].b64_json") from None
    try:
        with PILImage.open(io.BytesIO(image)) as header:
            width, height = header.size
    except PILImage.DecompressionBombError:
        # Pillow refuses to open an image this large. It is still an image, so its dimensions stay not measured.
        return Image(bytes=len(image))
    except (OSError, ValueError):
        raise InvalidResponseError(f"200 response with no readable image in data[{index}].b64_json") from None
    return Image(bytes=len(image), pixels=width * height, aspect_ratio=width / height)


def _is_token_count(value: object) -> bool:
    # The report turns counts into floats, which fails on an integer past their range.
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**63


def _read_usage(usage: object) -> Optional[Dict[str, object]]:
    """The token counts in ``usage``, or None if it holds none. A value that is no count is left out, as missing."""
    if not isinstance(usage, dict):
        return None
    counts: Dict[str, object] = {
        key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens") if _is_token_count(usage.get(key))
    }
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    # Cached tokens are part of the prompt tokens, so without a prompt count that covers them they are no count.
    if _is_token_count(cached) and "prompt_tokens" in counts and cached <= usage["prompt_tokens"]:
        counts["prompt_tokens_details"] = {"cached_tokens": cached}
    return counts or None


class ImageGenerationAPIData(InferenceAPIData):
    prompt: str

    def get_api_type(self) -> APIType:
        return APIType.ImageGeneration

    def get_route(self) -> str:
        return "/v1/images/generations"

    def _resolve_prompt_tokens(self, server_usage: Optional[Dict[str, object]], tokenizer: CustomTokenizer) -> int:
        """Input tokens as reported by the server, falling back to client-side tokenization."""
        prompt_tokens = server_usage.get("prompt_tokens") if server_usage else None
        return prompt_tokens if isinstance(prompt_tokens, int) else tokenizer.count_tokens(self.prompt)

    async def to_request_body(
        self, effective_model_name: str, max_tokens: int, ignore_eos: bool, streaming: bool
    ) -> RequestBody:
        # response_format is always sent: without it the server picks a default per model,
        # which can be a URL.
        return {"model": effective_model_name, "prompt": self.prompt, "response_format": "b64_json"}

    async def process_response(
        self, response: ClientResponse, config: APIConfig, tokenizer: CustomTokenizer, lora_adapter: Optional[str] = None
    ) -> InferenceInfo:
        body = await response.json()
        # The error payload is not quoted: it can sit beside images or echo a URL.
        if in_band_error(body) is not None:
            raise InBandError("200 response with an error payload")
        entries = body.get("data") if isinstance(body, dict) else None
        if not isinstance(entries, list) or not entries:
            raise InvalidResponseError("200 response with no images in data")
        images: List[Image] = [_measure_image(entry, index) for index, entry in enumerate(entries)]
        server_usage = _read_usage(body.get("usage"))
        return InferenceInfo(
            request_metrics=RequestMetrics(text=Text(input_tokens=self._resolve_prompt_tokens(server_usage, tokenizer))),
            response_metrics=UnaryResponseMetrics(
                output_tokens=0, server_usage=server_usage, image=Images(count=len(images), instances=images)
            ),
            lora_adapter=lora_adapter,
        )
