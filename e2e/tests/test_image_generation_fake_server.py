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
"""api.type image_generation from config to report, against a fake SGLang.

llm-d-inference-sim does not serve /v1/images/generations, so inference-perf runs against a small fake
that answers in the shape of SGLang's ImageResponse. The run loads YAML-shaped config with no
``output_distribution``, sends through the ``sglang`` client and writes the reports.
"""

import base64
import io
import json
from typing import Dict, List

import pytest
from aiohttp import web
from PIL import Image

from utils.accuracy import SUMMARY_REPORT
from utils.benchmark import run_benchmark_minimal
from utils.testdata import extract_tarball

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
PER_REQUEST_REPORT = "per_request_lifecycle_metrics.json"

pytestmark = pytest.mark.xdist_group(name="image_generation")


# The base64 of a red 64x32 PNG, which is 2048 pixels.
def png_base64() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 32), "red").save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


# 4 requests to a server that answers two images, no images, HTTP 500 and two images again -> 2 successes and 2
# failures; each request asks for base64; no report holds the images. Without the route -> 4 failures with HTTP 404.
@pytest.mark.parametrize(
    "data, has_route, successes, error_types",
    [
        (
            {"type": "synthetic", "input_distribution": {"type": "fixed", "min": 12, "max": 12, "mean": 12}},
            True,
            2,
            ["HTTP Error 500", "InvalidResponseError"],
        ),
        ({}, False, 0, ["HTTP Error 404"] * 4),
    ],
    ids=["route_synthetic_data", "no_route_default_data"],
)
async def test_image_generation_from_config_to_report(
    data: Dict[str, object], has_route: bool, successes: int, error_types: List[str]
) -> None:
    image = png_base64()
    bodies: List[Dict[str, object]] = []

    # GET /v1/models -> 200, which is what the sglang client waits for before the run.
    async def models(request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": "fake", "object": "model", "owned_by": "fake"}]})

    # The 1st and 4th request get two images, the 2nd an empty data list, the 3rd HTTP 500.
    async def images(request: web.Request) -> web.Response:
        bodies.append(await request.json())
        if len(bodies) == 3:
            return web.json_response({"detail": f"boom {image}"}, status=500)
        entries = [] if len(bodies) == 2 else [{"b64_json": image, "url": None}] * 2
        return web.json_response({"id": "x", "created": 1, "data": entries, "usage": None})

    app = web.Application()
    app.router.add_get("/v1/models", models)
    if has_route:
        app.router.add_post("/v1/images/generations", images)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        result = await run_benchmark_minimal(
            {
                "data": data,
                "load": {"type": "constant", "stages": [{"rate": 2, "duration": 2}], "num_workers": 1},
                "api": {"type": "image_generation"},
                "server": {"type": "sglang", "base_url": f"http://127.0.0.1:{runner.addresses[0][1]}"},
                "tokenizer": {"pretrained_model_name_or_path": str(extract_tarball(TOKENIZER_TARBALL))},
                "report": {"request_lifecycle": {"summary": True, "per_request": True}},
            },
            timeout_sec=120,
        )
    finally:
        await runner.cleanup()

    assert result.success and result.reports is not None, result.stdout
    assert len(bodies) == (4 if has_route else 0)
    for body in bodies:
        assert set(body) == {"model", "prompt", "response_format"}
        assert body["response_format"] == "b64_json"

    summary = result.reports[SUMMARY_REPORT]
    assert (summary["successes"]["count"], summary["failures"]["count"]) == (successes, 4 - successes)
    requests = result.reports[PER_REQUEST_REPORT]
    assert len(requests) == 4
    assert sum(request["error"] is None for request in requests) == successes
    assert sorted(request["error"]["error_type"] for request in requests if request["error"]) == error_types
    for request in requests:
        if not request["error"]:
            measured = request["info"]["response_metrics"]["image"]
            assert measured["count"] == 2
            assert [instance["pixels"] for instance in measured["instances"]] == [2048, 2048]
    assert image[:40] not in json.dumps(result.reports)
    assert image[:40] not in result.stdout

    if not successes:
        assert summary["successes"].get("output_image") is None
        assert summary["successes"]["throughput"].get("output_images_per_sec") is None
    else:
        assert summary["successes"]["output_image"]["count"]["mean"] == 2
        # 2 successes of 2 images each, over the run's own duration.
        rate = summary["successes"]["throughput"]["output_images_per_sec"]
        assert rate * summary["benchmark_time_seconds"] == pytest.approx(4)
        latency = summary["successes"]["latency"]
        assert latency["request_latency"]["mean"] > 0
        for key in ("time_to_first_token", "time_per_output_token", "inter_token_latency"):
            assert latency[key] is None, key
