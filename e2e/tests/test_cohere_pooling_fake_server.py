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
"""Cohere v2 embed and rerank from config to report, against a fake vLLM.

llm-d-inference-sim serves neither /v2/embed nor /v2/rerank, so inference-perf runs
against ``FakeCoherePoolingServer``
(``tests/required/integration/fake_cohere_pooling_server.py``), which checks and
answers requests as vLLM's source does.

Embed has its own API type because both its request and its token counts are shaped
differently from /v1/embeddings. Rerank on /v2/rerank needs only ``api.rerank.route``.
"""

import sys
from pathlib import Path
from typing import Dict

import pytest

from utils.accuracy import SUMMARY_REPORT, assert_successful_run, response_metrics
from utils.benchmark import BenchmarkResult, run_benchmark_minimal
from utils.testdata import extract_tarball

# The fake server lives with the integration tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "required" / "integration"))
from fake_cohere_pooling_server import MODEL, FakeCoherePoolingServer  # noqa: E402

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
INPUT_LEN = 12
# Unlike any count the client could make itself, so a report of it came from the server.
SERVER_TOKENS = 77
N_REQUESTS = 4

pytestmark = pytest.mark.xdist_group(name="cohere_pooling")


# Runs N_REQUESTS synthetic requests with the given api block against the fake server.
async def _run(server: FakeCoherePoolingServer, api: Dict[str, object]) -> BenchmarkResult:
    return await run_benchmark_minimal(
        {
            "data": {
                "type": "synthetic",
                "input_distribution": {"type": "fixed", "min": INPUT_LEN, "max": INPUT_LEN, "mean": INPUT_LEN},
            },
            "load": {"type": "constant", "stages": [{"rate": 2, "duration": N_REQUESTS // 2}], "num_workers": 1},
            "api": api,
            "server": {"type": "vllm", "base_url": server.base_url},
            "tokenizer": {"pretrained_model_name_or_path": str(extract_tarball(TOKENIZER_TARBALL))},
            "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
        },
        timeout_sec=120,
    )


# Without options -> POST /v2/embed with only model and one text; with options -> that many texts and Cohere's
# own field names. Both report the count in meta.billed_units, request latency and no TTFT, and store neither vectors nor texts.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options, batch, sent",
    [
        pytest.param({}, 1, {}, id="defaults"),
        pytest.param(
            {
                "embeddings": {
                    "batch_size": 3,
                    "dimensions": 256,
                    "encoding_format": "base64",
                    "input_type": "search_query",
                }
            },
            3,
            {"output_dimension": 256, "embedding_types": ["base64"], "input_type": "search_query"},
            id="all_options",
        ),
    ],
)
async def test_cohere_embed_from_config_to_report(options: Dict[str, object], batch: int, sent: Dict[str, object]) -> None:
    async with FakeCoherePoolingServer(input_tokens=SERVER_TOKENS, input_types=("search_query",)) as server:
        result = await _run(server, {"type": "cohere_embed", **options})

    entries = assert_successful_run(result, N_REQUESTS)
    assert len(server.served) == N_REQUESTS
    for path, body in server.served:
        texts = body.pop("texts")
        assert isinstance(texts, list) and len(texts) == batch and all(texts)
        assert (path, body) == ("/v2/embed", {"model": MODEL, **sent})
    for entry in entries:
        assert entry["info"]["request_metrics"]["text"]["input_tokens"] == SERVER_TOKENS
        assert response_metrics(entry)["output_tokens"] == 0
        assert entry["response"] == "{}"
    assert result.reports is not None
    latency = result.reports[SUMMARY_REPORT]["successes"]["latency"]
    assert latency["request_latency"]["mean"] > 0
    assert not latency.get("time_to_first_token")


# A healthy server without the /v2/embed route -> every request is reported as failed, none as a success.
@pytest.mark.asyncio
async def test_cohere_embed_reports_a_missing_route_as_failures() -> None:
    async with FakeCoherePoolingServer(input_tokens=SERVER_TOKENS, serve_embed=False) as server:
        result = await _run(server, {"type": "cohere_embed"})

    assert result.reports is not None
    summary = result.reports[SUMMARY_REPORT]
    assert summary["successes"]["count"] == 0
    assert summary["failures"]["count"] == N_REQUESTS
    assert "404 - other" in str(summary["failures"])


# The types that already work reach the same server: /v1/embeddings, and Cohere's /v2/rerank by route alone, with
# the query and documents under the default field names and the server's count in the report.
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api, path, fields",
    [
        pytest.param({"type": "embeddings"}, "/v1/embeddings", {"model", "input"}, id="openai_embeddings"),
        pytest.param(
            {"type": "rerank", "rerank": {"route": "/v2/rerank", "document_count": 3}},
            "/v2/rerank",
            {"model", "query", "documents"},
            id="cohere_rerank",
        ),
    ],
)
async def test_existing_types_need_no_cohere_shape(api: Dict[str, object], path: str, fields: set[str]) -> None:
    async with FakeCoherePoolingServer(input_tokens=SERVER_TOKENS) as server:
        result = await _run(server, api)

    entries = assert_successful_run(result, N_REQUESTS)
    assert [(p, set(body)) for p, body in server.served] == [(path, fields)] * N_REQUESTS
    assert {e["info"]["request_metrics"]["text"]["input_tokens"] for e in entries} == {SERVER_TOKENS}
