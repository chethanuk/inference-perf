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
"""In-process stand-in for vLLM's Cohere chat route, /cohere/v2/chat.

llm-d-inference-sim does not serve the route, so the e2e tier points
inference-perf at this instead. The shapes are the ones vLLM v0.35.0 writes in
vllm/entrypoints/cohere/protocol.py and serving.py: a stream is bare ``data:``
frames, message-start, one content block of content-delta events, message-end
with the finish reason and usage, then ``[DONE]``. Every request gets the same
scripted tokens, one per content-delta, and the server records when each request
arrived and when each content-delta was sent.
"""

import asyncio
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import TracebackType
from typing import Optional

from aiohttp import web

MODEL = "fake-command"
RESPONSE_ID = "chatcmpl-1"


@dataclass
class ServedCohereChat:
    """What the fake did for one request. Times are perf_counter() stamps,
    send_times one per content-delta, taken after it was written and drained."""

    route: str
    body: dict[str, object]
    arrival_time: float = 0.0
    send_times: list[float] = field(default_factory=list)


class FakeCohereServer:
    """Serves POST /cohere/v2/chat, streamed or unary, GET /health and GET /v1/models, plus a
    unary POST /v1/chat/completions so a control run can use the same server.
    Use as an async context manager; ``base_url`` is the server root."""

    def __init__(
        self, tokens: list[str], *, first_token_delay: float = 0.0, delay: float = 0.0, prompt_tokens: int = 4
    ) -> None:
        self.tokens = tokens
        self.first_token_delay = first_token_delay
        self.delay = delay
        self.prompt_tokens = prompt_tokens
        self.served: list[ServedCohereChat] = []
        self._runner: Optional[web.AppRunner] = None
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    # vLLM writes the same counts in both blocks. Here billed_units is 100 higher, so a report
    # that read the billed counts would show it. Cohere types the counts as floats.
    def _usage(self) -> dict[str, object]:
        prompt, output = float(self.prompt_tokens), float(len(self.tokens))
        return {
            "billed_units": {"input_tokens": prompt + 100, "output_tokens": output + 100},
            "tokens": {"input_tokens": prompt, "output_tokens": output},
        }

    async def _health(self, request: web.Request) -> web.Response:
        return web.Response(status=200)

    async def _models(self, request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "vllm"}]})

    async def _openai_chat(self, request: web.Request) -> web.Response:
        self.served.append(ServedCohereChat(route=request.path, body=await request.json(), arrival_time=time.perf_counter()))
        count = len(self.tokens)
        return web.json_response(
            {
                "choices": [{"message": {"role": "assistant", "content": "".join(self.tokens)}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": self.prompt_tokens, "completion_tokens": count},
            }
        )

    async def _chat(self, request: web.Request) -> web.StreamResponse:
        served = ServedCohereChat(route=request.path, body=await request.json(), arrival_time=time.perf_counter())
        self.served.append(served)
        if served.body.get("stream") is not True:
            await asyncio.sleep(self.first_token_delay + self.delay * len(self.tokens))
            return web.json_response(
                {
                    "id": RESPONSE_ID,
                    "finish_reason": "MAX_TOKENS",
                    "message": {"role": "assistant", "content": [{"type": "text", "text": "".join(self.tokens)}]},
                    "usage": self._usage(),
                }
            )

        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)

        async def send(event: Mapping[str, object]) -> None:
            await response.write(f"data: {json.dumps(event)}\n\n".encode())

        await send({"type": "message-start", "id": RESPONSE_ID, "delta": {"message": {"role": "assistant"}}})
        await send({"type": "content-start", "index": 0, "delta": {"message": {"content": {"type": "text", "text": ""}}}})
        for index, token in enumerate(self.tokens):
            await asyncio.sleep(self.delay if index else self.first_token_delay)
            await send({"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": token}}}})
            served.send_times.append(time.perf_counter())
        await send({"type": "content-end", "index": 0})
        await send(
            {"type": "message-end", "id": RESPONSE_ID, "delta": {"finish_reason": "MAX_TOKENS", "usage": self._usage()}}
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    async def __aenter__(self) -> "FakeCohereServer":
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_get("/v1/models", self._models)
        app.router.add_post("/cohere/v2/chat", self._chat)
        app.router.add_post("/v1/chat/completions", self._openai_chat)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = self._runner.addresses[0][1]
        return self

    async def __aexit__(
        self, exc_type: Optional[type[BaseException]], exc: Optional[BaseException], tb: Optional[TracebackType]
    ) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
