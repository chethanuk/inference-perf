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
"""api.type kserve_v2_infer from config to report, against a fake TGI.

llm-d-inference-sim does not serve the KServe v2 infer route, so inference-perf
runs against ``FakeTGIServer`` (``tests/required/integration/fake_tgi_server.py``),
which answers in the shape TGI's router writes. The fake encodes our reading of
that router, not a real TGI.
"""

import sys
from pathlib import Path

import pytest

from utils.accuracy import assert_successful_run, client_output_tokens, response_metrics
from utils.benchmark import run_benchmark_minimal
from utils.testdata import extract_tarball

# The fake server lives with the integration tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "required" / "integration"))
from fake_tgi_server import FakeTGIServer  # noqa: E402

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
N_REQUESTS = 6

pytestmark = pytest.mark.xdist_group(name="tgi")


# 6 mock prompts to model "org/m" with only api.type set -> each on the infer route with the model as one path segment
# and its own id, the prompt's bytes in tensor "input"; the 3 tokens of " the lazy dog" reported per request, with no
# server counts.
@pytest.mark.asyncio
async def test_kserve_v2_infer_from_config_to_report() -> None:
    async with FakeTGIServer([" the", " lazy", " dog"]) as server:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "mock"},
                "load": {"type": "constant", "stages": [{"rate": 2, "duration": 3}], "num_workers": 1},
                "api": {"type": "kserve_v2_infer"},
                "server": {"type": "tgi", "base_url": server.base_url, "model_name": "org/m"},
                "tokenizer": {"pretrained_model_name_or_path": str(extract_tarball(TOKENIZER_TARBALL))},
                "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
            },
            timeout_sec=120,
        )

    entries = assert_successful_run(result, N_REQUESTS)
    assert [client_output_tokens(entry) for entry in entries] == [3] * N_REQUESTS
    assert all(response_metrics(entry)["server_usage"] is None for entry in entries)

    assert [served.route for served in server.served] == ["/v2/models/org%2Fm/versions/1/infer"] * N_REQUESTS
    assert len({str(served.body["id"]) for served in server.served}) == N_REQUESTS
    for served in server.served:
        inputs = served.body["inputs"]
        assert isinstance(inputs, list) and len(inputs) == 1
        assert inputs[0]["name"] == "input"
        assert bytes(inputs[0]["data"]).startswith(b"1 2 3 ")
