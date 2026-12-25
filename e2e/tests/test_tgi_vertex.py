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
"""api.type vertex from config to report, with each body it can wrap, against a fake TGI (#969).

llm-d-inference-sim does not serve /vertex, so inference-perf runs against
``FakeTGIServer`` (``tests/required/integration/fake_tgi_server.py``), which
answers ``{"predictions": ["<text>"]}`` as TGI's router does.

A correct run sends one instance per request to /vertex, and reports the input
and output lengths counted from the text, a request latency that covers the
server's generation time, and no TTFT, TPOT or ITL: the response carries no
token times and no usage.
"""

import sys
from pathlib import Path

import pytest

from utils.accuracy import SUMMARY_REPORT, assert_successful_run, client_output_tokens, request_body, response_metrics
from utils.benchmark import run_benchmark_minimal
from utils.testdata import extract_tarball

# The fake server lives with the integration tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "required" / "integration"))
from fake_tgi_server import FakeTGIServer  # noqa: E402

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
# Nine tokens under the gemma tokenizer, without special tokens.
TOKENS = ["The", " quick", " brown", " fox", " jumps", " over", " the", " lazy", " dog"]
INPUT_TOKENS = 12
MAX_TOKENS = 9
TOKEN_DELAY = 0.02
RATE = 2
DURATION = 3
N_REQUESTS = RATE * DURATION

pytestmark = pytest.mark.xdist_group(name="tgi")


# A length distribution that always gives n.
def _fixed(n: int) -> dict[str, object]:
    return {"type": "fixed", "min": n, "max": n, "mean": n, "std_dev": 0, "total_count": N_REQUESTS}


# 6 requests of 12 input tokens and at most 9 output tokens, wrapping a generate body (the default) or a chat body
# -> each a POST /vertex holding only `instances`, with that one body. The report has 12 input and 9 output tokens
# per request, a latency of at least the server's 9 x 20 ms, no server usage or finish reason, and no TTFT, TPOT or ITL.
@pytest.mark.asyncio
@pytest.mark.parametrize("options, instance", [({}, "generate"), ({"vertex": {"instance": "chat"}}, "chat")])
async def test_vertex_from_config_to_report(options: dict[str, object], instance: str) -> None:
    tokenizer_path = str(extract_tarball(TOKENIZER_TARBALL))

    async with FakeTGIServer(TOKENS, delay=TOKEN_DELAY) as server:
        result = await run_benchmark_minimal(
            {
                "data": {
                    "type": "synthetic",
                    "input_distribution": _fixed(INPUT_TOKENS),
                    "output_distribution": _fixed(MAX_TOKENS),
                },
                "load": {"type": "constant", "stages": [{"rate": RATE, "duration": DURATION}], "num_workers": 1},
                "api": {"type": "vertex", **options},
                "server": {"type": "tgi", "model_name": "m", "base_url": server.base_url, "ignore_eos": False},
                "tokenizer": {"pretrained_model_name_or_path": tokenizer_path},
                "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
            },
            timeout_sec=120,
        )

    entries = assert_successful_run(result, N_REQUESTS)

    assert len(server.served) == N_REQUESTS
    for served in server.served:
        assert served.route == "/vertex"
        assert set(served.body) == {"instances"}
        instances = served.body["instances"]
        assert isinstance(instances, list) and len(instances) == 1
        if instance == "generate":
            prompt = instances[0]["inputs"]
            assert instances[0] == {"inputs": prompt, "parameters": {"max_new_tokens": MAX_TOKENS, "details": True}}
        else:
            prompt = instances[0]["messages"][0]["content"]
            assert instances[0] == {
                "model": "m",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": MAX_TOKENS,
                "ignore_eos": False,
                "stream": False,
            }
        assert prompt

    assert sorted(str(request_body(entry)) for entry in entries) == sorted(str(served.body) for served in server.served)
    assert [client_output_tokens(entry) for entry in entries] == [len(TOKENS)] * N_REQUESTS
    assert all(response_metrics(entry).get("server_usage") is None for entry in entries)

    assert result.reports is not None
    summary = result.reports[SUMMARY_REPORT]["successes"]
    assert summary["prompt_tokens"]["mean"] == INPUT_TOKENS
    assert summary["output_len"]["mean"] == len(TOKENS)
    assert summary["client_fallback_requests"] == {"prompt": N_REQUESTS, "output": N_REQUESTS}
    assert summary["finish_reasons"] == {}
    latency = summary["latency"]
    assert latency["request_latency"]["min"] >= TOKEN_DELAY * len(TOKENS)
    for metric in ("time_to_first_token", "time_per_output_token", "inter_token_latency"):
        assert latency[metric] is None
