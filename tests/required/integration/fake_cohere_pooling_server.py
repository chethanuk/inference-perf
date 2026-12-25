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
"""In-process stand-in for vLLM's Cohere v2 routes, /v2/embed and /v2/rerank.

llm-d-inference-sim serves neither, so the e2e tier points inference-perf at this
instead. Requests are checked and answered as vLLM's CohereEmbedRequest,
CohereEmbedResponse, RerankRequest and RerankResponse do
(vllm/entrypoints/pooling/{embed,scoring}/protocol.py at vLLM commit 77e128b7).
/v1/embeddings is served too, as the route the Cohere one is compared with.

This encodes our reading of vLLM's source, not vLLM itself.
"""

from types import TracebackType
from typing import Dict, List, Optional, Tuple, Type

from aiohttp import web

MODEL = "fake-vllm-pooling"
EMBED_FIELDS = {"model", "texts", "input_type", "output_dimension", "embedding_types"}


class FakeCoherePoolingServer:
    """Records each (path, body) it is sent. ``input_types`` are the ones the model has
    task instructions for. With ``serve_embed`` False the server is healthy but has no
    /v2/embed, as vLLM is when the model cannot embed. ``base_url`` is the server root."""

    def __init__(self, *, input_tokens: int, input_types: Tuple[str, ...] = (), serve_embed: bool = True) -> None:
        self.input_tokens = input_tokens
        self.input_types = input_types
        self.serve_embed = serve_embed
        self.served: List[Tuple[str, Dict[str, object]]] = []
        self._runner: Optional[web.AppRunner] = None
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def _health(self, request: web.Request) -> web.Response:
        return web.Response()

    async def _models(self, request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "vllm"}]})

    async def _body(self, request: web.Request) -> Dict[str, object]:
        body: Dict[str, object] = await request.json()
        self.served.append((request.path, body))
        return body

    async def _embed(self, request: web.Request) -> web.Response:
        body = await self._body(request)
        texts, input_type = body.get("texts"), body.get("input_type")
        if not isinstance(texts, list) or not texts or set(body) - EMBED_FIELDS:
            return web.json_response({"error": {"message": "bad request", "code": 400}}, status=400)
        if input_type is not None and input_type not in self.input_types:
            message = f"Unsupported input_type {input_type!r}."
            return web.json_response({"error": {"message": message, "code": 400}}, status=400)
        types = body.get("embedding_types") or ["float"]
        assert isinstance(types, list)
        vectors: List[object] = ["AACAPw==" if types == ["base64"] else [1.0] for _ in texts]
        return web.json_response(
            {
                "id": f"embd-{len(self.served)}",
                "embeddings": {types[0]: vectors},
                "texts": texts,
                "meta": {
                    "api_version": {"version": "2"},
                    "billed_units": {"input_tokens": self.input_tokens, "image_tokens": 0},
                },
                "response_type": "embeddings_by_type",
            }
        )

    async def _rerank(self, request: web.Request) -> web.Response:
        body = await self._body(request)
        documents = body["documents"]
        assert isinstance(documents, list)
        results = [{"index": i, "document": {"text": d}, "relevance_score": 0.5} for i, d in enumerate(documents)]
        return web.json_response({"id": "score-1", "model": MODEL, "usage": self._usage(), "results": results})

    async def _openai_embeddings(self, request: web.Request) -> web.Response:
        await self._body(request)
        data = [{"index": 0, "object": "embedding", "embedding": [1.0]}]
        return web.json_response({"id": "embd-1", "object": "list", "model": MODEL, "data": data, "usage": self._usage()})

    def _usage(self) -> Dict[str, int]:
        return {"prompt_tokens": self.input_tokens, "total_tokens": self.input_tokens}

    async def __aenter__(self) -> "FakeCoherePoolingServer":
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_get("/v1/models", self._models)
        app.router.add_post("/v1/embeddings", self._openai_embeddings)
        app.router.add_post("/v2/rerank", self._rerank)
        if self.serve_embed:
            app.router.add_post("/v2/embed", self._embed)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = self._runner.addresses[0][1]
        return self

    async def __aexit__(
        self, exc_type: Optional[Type[BaseException]], exc: Optional[BaseException], tb: Optional[TracebackType]
    ) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
