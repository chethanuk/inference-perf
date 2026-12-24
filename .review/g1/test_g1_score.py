"""G1 for issue 973: drive the CLI from config against strict stand-ins for vLLM /score and SGLang /v1/score."""
import sys
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "e2e"), str(ROOT)]
from utils.benchmark import run_benchmark_minimal  # noqa: E402
from utils.testdata import extract_tarball  # noqa: E402

LABELS = [9454, 2753]


class Server:
    def __init__(self) -> None:
        self.ok: list[dict[str, Any]] = []
        self.bad: list[dict[str, Any]] = []

    async def ready(self, _: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": "m", "object": "model"}]})

    # vLLM ScoreRequest: queries + documents|items; ScoreResponse: data[].score
    async def vllm(self, r: web.Request) -> web.Response:
        b = await r.json()
        if "queries" not in b or not ({"documents", "items"} & set(b)):
            self.bad.append(b)
            return web.json_response({"error": {"message": "bad vllm body"}}, status=400)
        self.ok.append(b)
        return web.json_response({"id": "s", "object": "list", "model": "m", "created": 1,
            "data": [{"index": 0, "object": "score", "score": 0.5}], "usage": {"prompt_tokens": 30, "total_tokens": 30}})

    # SGLang ScoringRequest on a CausalLM: query, items, label_token_ids; ScoringResponse: scores[][]
    async def sglang(self, r: web.Request) -> web.Response:
        b = await r.json()
        if not b.get("label_token_ids") or not isinstance(b.get("items"), list):
            self.bad.append(b)
            return web.json_response({"object": "error", "message": "label_token_ids is required for generation (CausalLM) models."}, status=400)
        self.ok.append(b)
        return web.json_response({"scores": [[0.7, 0.3] for _ in b["items"]], "model": "m",
            "usage": {"prompt_tokens": 72, "total_tokens": 72, "completion_tokens": 0}, "object": "scoring"})


RERANK_SGL = {"type": "rerank", "rerank": {"route": "/v1/score", "query_field": "query", "documents_field": "items", "document_count": 3}}
RERANK_VLLM = {"type": "rerank", "rerank": {"route": "/score", "query_field": "queries", "documents_field": "documents", "document_count": 3}}
GEN = {"type": "vllm_generative_scoring", "vllm_generative_scoring": {"label_token_ids": LABELS, "item_count": 3}}
NEW = {"type": "sglang_score", "sglang_score": {"label_token_ids": LABELS, "item_count": 3}}


@pytest.mark.asyncio
@pytest.mark.parametrize("engine,api", [
    pytest.param("sglang", NEW, id="sglang-new-type"),
    pytest.param("sglang", GEN, id="sglang-via-generative-scoring"),
    pytest.param("sglang", RERANK_SGL, id="sglang-via-rerank"),
    pytest.param("vllm", RERANK_SGL, id="vllm-client-rerank-to-v1-score"),
    pytest.param("vllm", RERANK_VLLM, id="vllm-score-via-rerank"),
])
async def test_score_request_reaches_server(engine: str, api: dict[str, Any], request: pytest.FixtureRequest) -> None:
    s = Server()
    app = web.Application()
    for p in ("/health", "/v1/models", "/metrics", "/health_generate"):
        app.router.add_get(p, s.ready)
    app.router.add_post("/score", s.vllm)
    app.router.add_post("/v1/score", s.sglang)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]
    try:
        res = await run_benchmark_minimal({
            "data": {"type": "synthetic", "input_distribution": {"type": "fixed", "min": 12, "max": 12, "mean": 12}},
            "load": {"type": "constant", "stages": [{"rate": 2, "duration": 2}], "num_workers": 1},
            "api": api,
            "server": {"type": engine, "base_url": f"http://127.0.0.1:{port}", "model_name": "m"},
            "tokenizer": {"pretrained_model_name_or_path": str(extract_tarball("e2e/testdata/models/google_gemma-3-270m.tar.gz"))},
            "report": {"request_lifecycle": {"summary": True, "per_request": True}},
        }, timeout_sec=150)
    finally:
        await runner.cleanup()
    print("OK", len(s.ok), "BAD", len(s.bad), "sent keys", sorted((s.ok + s.bad)[0]) if s.ok or s.bad else None)
    tail = "\n".join(res.stdout.strip().splitlines()[-4:])
    assert len(s.ok) == 4, f"accepted={len(s.ok)} rejected={len(s.bad)}\n{tail}"
