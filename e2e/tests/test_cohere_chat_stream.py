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
"""api.type cohere_chat from config to report, streamed and unary, against a fake vLLM.

llm-d-inference-sim does not serve /cohere/v2/chat, so inference-perf runs against
``FakeCohereServer`` (``tests/required/integration/fake_cohere_server.py``), which
answers in the shapes vLLM writes. The server stamps when each request arrived and
when each content-delta was sent.

A correct run posts model, messages, max_tokens and stream to /cohere/v2/chat,
reports N output tokens per request, matching ``usage.tokens.output_tokens``, and
TTFT and TPOT that agree with the server's stamps.
"""

import statistics
import sys
from pathlib import Path

import pytest
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from utils.accuracy import (
    SUMMARY_REPORT,
    assert_successful_run,
    client_output_tokens,
    response_metrics,
    server_completion_tokens,
)
from utils.benchmark import run_benchmark_minimal
from utils.testdata import extract_tarball

# The fake server lives with the integration tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "required" / "integration"))
from fake_cohere_server import MODEL, FakeCohereServer  # noqa: E402

TOKENIZER_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"
CORPUS = "The quick brown fox jumps over the lazy dog while the farmer counts his sheep before dawn."
N_TOKENS = 16
PROMPT_TOKENS = 4
TOKEN_DELAY = 0.02
# Well past FIRST_TOKEN_TOLERANCE, so TTFT taken from the text-free message-start event fails.
FIRST_TOKEN_DELAY = 0.2
RATE = 2
DURATION = 3
N_REQUESTS = RATE * DURATION

# How far a reported mean may sit from the server's, in seconds (as in
# test_ollama_stream.py).
FIRST_TOKEN_TOLERANCE = 0.06
PER_TOKEN_TOLERANCE = 0.008

pytestmark = pytest.mark.xdist_group(name="cohere")


# The first n tokens of `corpus` as n strings of one token each, cut at the
# tokenizer's own offsets. Fails if a piece does not re-encode to one token.
def _one_token_chunks(tokenizer: PreTrainedTokenizerBase, corpus: str, n: int) -> list[str]:
    offsets = tokenizer(corpus, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    assert len(offsets) >= n, f"corpus has {len(offsets)} tokens, need {n}"
    starts = [offset[0] for offset in offsets[:n]] + [offsets[n - 1][1]]
    chunks = [corpus[a:b] for a, b in zip(starts[:-1], starts[1:], strict=True)]

    def count(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False).input_ids)

    assert count("".join(chunks)) == n and all(count(chunk) == 1 for chunk in chunks), chunks
    return chunks


# The config for one run: 6 requests at 2 per second through server.type vllm, one worker, per-request report.
def _config(api: dict[str, object], base_url: str, tokenizer_path: str) -> dict[str, object]:
    return {
        "data": {"type": "mock"},
        "load": {"type": "constant", "stages": [{"rate": RATE, "duration": DURATION}], "num_workers": 1},
        "api": api,
        "server": {"type": "vllm", "base_url": base_url},
        "tokenizer": {"pretrained_model_name_or_path": tokenizer_path},
        "report": {"request_lifecycle": {"summary": True, "per_stage": True, "per_request": True}},
    }


# Control: api.type chat against the same server and config -> 6 requests on /v1/chat/completions,
# 16 output tokens each. Checks no timing, so a loaded machine cannot fail it.
@pytest.mark.asyncio
async def test_openai_chat_control_from_config_to_report() -> None:
    tokenizer_path = str(extract_tarball(TOKENIZER_TARBALL))
    tokens = _one_token_chunks(AutoTokenizer.from_pretrained(tokenizer_path), CORPUS, N_TOKENS)

    async with FakeCohereServer(tokens, prompt_tokens=PROMPT_TOKENS) as server:
        result = await run_benchmark_minimal(
            _config({"type": "chat", "streaming": False}, server.base_url, tokenizer_path), timeout_sec=120
        )

    entries = assert_successful_run(result, N_REQUESTS)
    assert [client_output_tokens(entry) for entry in entries] == [N_TOKENS] * N_REQUESTS
    assert [server_completion_tokens(entry) for entry in entries] == [N_TOKENS] * N_REQUESTS
    assert [served.route for served in server.served] == ["/v1/chat/completions"] * N_REQUESTS


# 6 requests of 16 one-token deltas, 200 ms to the first and 20 ms apart -> each on /cohere/v2/chat with only
# model, messages, max_tokens and stream; the report has 16 output and 4 prompt tokens per request and finish
# reason MAX_TOKENS. Streamed: also no token count mismatch, and TTFT and TPOT close to the server's stamps.
@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_cohere_chat_from_config_to_report(streaming: bool) -> None:
    tokenizer_path = str(extract_tarball(TOKENIZER_TARBALL))
    tokens = _one_token_chunks(AutoTokenizer.from_pretrained(tokenizer_path), CORPUS, N_TOKENS)

    async with FakeCohereServer(
        tokens, first_token_delay=FIRST_TOKEN_DELAY, delay=TOKEN_DELAY, prompt_tokens=PROMPT_TOKENS
    ) as server:
        result = await run_benchmark_minimal(
            _config({"type": "cohere_chat", "streaming": streaming}, server.base_url, tokenizer_path),
            timeout_sec=120,
        )

    entries = assert_successful_run(result, N_REQUESTS)
    assert [client_output_tokens(entry) for entry in entries] == [N_TOKENS] * N_REQUESTS
    assert [server_completion_tokens(entry) for entry in entries] == [N_TOKENS] * N_REQUESTS
    assert all(response_metrics(entry)["server_usage"]["prompt_tokens"] == PROMPT_TOKENS for entry in entries)
    assert all(response_metrics(entry)["finish_reason"] == "MAX_TOKENS" for entry in entries)

    assert len(server.served) == N_REQUESTS
    for served in server.served:
        assert served.route == "/cohere/v2/chat"
        assert set(served.body) == {"model", "messages", "max_tokens", "stream"}
        assert served.body["model"] == MODEL
        assert served.body["stream"] is streaming
        messages, max_tokens = served.body["messages"], served.body["max_tokens"]
        assert isinstance(messages, list) and messages[0]["role"] == "user" and messages[0]["content"]
        assert isinstance(max_tokens, int) and max_tokens > 0

    assert result.reports is not None
    summary = result.reports[SUMMARY_REPORT]["successes"]
    if not streaming:
        return

    assert summary["token_count_mismatches"] == 0
    latency = summary["latency"]
    assert latency["inter_token_latency"] is not None

    expected_ttft = statistics.mean(r.send_times[0] - r.arrival_time for r in server.served)
    expected_per_token = statistics.mean((r.send_times[-1] - r.send_times[0]) / (N_TOKENS - 1) for r in server.served)
    assert latency["time_to_first_token"]["mean"] == pytest.approx(expected_ttft, abs=FIRST_TOKEN_TOLERANCE)
    assert latency["time_per_output_token"]["mean"] == pytest.approx(expected_per_token, abs=PER_TOKEN_TOLERANCE)
