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
"""api.rerank.text_objects from config to report, against a fake /v1/ranking.

The request and reply shapes are the ones in NVIDIA's guide for NIM reranking:
https://docs.nvidia.com/nim/nemo-retriever/reranking/latest/using-reranking.html
The fake answers 422 when the query or a passage is not a ``{"text": ...}``
object. This encodes our reading of that guide, not NIM itself.
"""

from typing import Any, Dict, List

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from utils.accuracy import SUMMARY_REPORT, assert_successful_run, response_metrics
from utils.benchmark import run_benchmark_minimal
from utils.testdata import extract_tarball

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
MODEL = "fake-reranker"
DOCUMENT_COUNT = 3
PROMPT_TOKENS = 123
RATE = 2
DURATION = 3
N_REQUESTS = RATE * DURATION


# {"text": "a"} -> True; "a", {"text": ""} and {"text": "a", "x": 1} -> False.
def _is_text_object(value: object) -> bool:
    return isinstance(value, dict) and set(value) == {"text"} and isinstance(value["text"], str) and value["text"] != ""


# 6 requests with 3 passages each and text_objects on -> each a POST /v1/ranking with only model, query and passages,
# the query and every passage a {"text": ...} object; 6 successes, the server's 123 prompt tokens kept, 0 output
# tokens, request latency reported and TTFT, TPOT, ITL and NTPOT not.
@pytest.mark.asyncio
async def test_rerank_text_objects_from_config_to_report() -> None:
    bodies: List[Dict[str, Any]] = []

    # GET /health -> 200 with an empty body.
    async def health(request: web.Request) -> web.Response:
        return web.Response()

    # Text objects -> 200 with one ranking per passage and usage 123; bare strings -> 422.
    async def ranking(request: web.Request) -> web.Response:
        body = await request.json()
        bodies.append(body)
        passages = body.get("passages")
        if not _is_text_object(body.get("query")) or not passages or not all(map(_is_text_object, passages)):
            return web.json_response({"detail": "query and passages must be text objects"}, status=422)
        rankings = [{"index": i, "logit": -1.0 - i} for i in range(len(passages))]
        usage = {"prompt_tokens": PROMPT_TOKENS, "total_tokens": PROMPT_TOKENS}
        return web.json_response({"rankings": rankings, "usage": usage})

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_post("/v1/ranking", ranking)

    async with TestServer(app) as server:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "synthetic", "input_distribution": {"type": "fixed", "min": 8, "max": 8, "mean": 8}},
                "load": {"type": "constant", "stages": [{"rate": RATE, "duration": DURATION}], "num_workers": 1},
                "api": {
                    "type": "rerank",
                    "rerank": {
                        "document_count": DOCUMENT_COUNT,
                        "route": "/v1/ranking",
                        "documents_field": "passages",
                        "text_objects": True,
                    },
                },
                "server": {"type": "vllm", "model_name": MODEL, "base_url": str(server.make_url("")).rstrip("/")},
                "tokenizer": {"pretrained_model_name_or_path": str(extract_tarball(TOKENIZER_TARBALL))},
                "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
            },
            timeout_sec=120,
        )

    entries = assert_successful_run(result, N_REQUESTS)
    assert len(bodies) == N_REQUESTS
    for body in bodies:
        assert set(body) == {"model", "query", "passages"}
        assert body["model"] == MODEL
        assert _is_text_object(body["query"])
        assert len(body["passages"]) == DOCUMENT_COUNT and all(map(_is_text_object, body["passages"]))

    for entry in entries:
        assert response_metrics(entry)["server_usage"]["prompt_tokens"] == PROMPT_TOKENS
        assert response_metrics(entry)["output_tokens"] == 0

    assert result.reports is not None
    successes = result.reports[SUMMARY_REPORT]["successes"]
    assert successes["prompt_tokens"]["mean"] == PROMPT_TOKENS
    latency = successes["latency"]
    assert latency["request_latency"]["mean"] > 0
    for key in ("time_to_first_token", "time_per_output_token", "inter_token_latency", "normalized_time_per_output_token"):
        assert latency[key] is None, key
