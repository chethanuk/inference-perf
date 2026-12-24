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
"""Token timings the report reads from each API type's raw stream chunks, at fixed timestamps."""

import json
from unittest.mock import MagicMock

import pytest

from inference_perf.apis.base import InferenceInfo, RequestLifecycleMetric, StreamedResponseMetrics
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import compute_request_latency_metrics, correct_streamed_response_metrics


# One token per whitespace-separated word, so "hmm Hi" -> 2.
def _word_tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.count_tokens.side_effect = lambda text, *args, **kwargs: len((text or "").split())
    return tokenizer


ROLE_ONLY: dict[str, object] = {"choices": [{"delta": {"role": "assistant"}}]}

# api type -> (first event without text, one-word reasoning event or None, text event for "Hi", last event).
SHAPES: dict[str, tuple[dict[str, object], dict[str, object] | None, dict[str, object], dict[str, object]]] = {
    "chat": (
        ROLE_ONLY,
        {"choices": [{"delta": {"reasoning_content": "hmm"}}]},
        {"choices": [{"delta": {"content": "Hi"}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ),
    "completion": (
        {"choices": [{"text": ""}]},
        None,
        {"choices": [{"text": "Hi"}]},
        {"choices": [{"text": "", "finish_reason": "stop"}]},
    ),
    "responses": (
        {"type": "response.created", "response": {"id": "r1"}},
        {"type": "response.reasoning_text.delta", "delta": "hmm"},
        {"type": "response.output_text.delta", "delta": "Hi"},
        {"type": "response.completed", "response": {"status": "completed"}},
    ),
    "anthropic_messages": (
        {"type": "message_start", "message": {"id": "m1"}},
        {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hmm"}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
    ),
    "cohere_chat": (
        {"type": "message-start", "id": "c1", "delta": {"message": {"role": "assistant"}}},
        {"type": "content-delta", "index": 0, "delta": {"message": {"content": {"thinking": "hmm"}}}},
        {"type": "content-delta", "index": 1, "delta": {"message": {"content": {"text": "Hi"}}}},
        {"type": "message-end", "delta": {"finish_reason": "COMPLETE"}},
    ),
    # vLLM's reasoning event when the server runs with cohere_is_reasoning_model off.
    "cohere_chat_tool_plan": (
        {"type": "message-start", "id": "c1", "delta": {"message": {"role": "assistant"}}},
        {"type": "tool-plan-delta", "delta": {"message": {"tool_plan": "hmm"}}},
        {"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": "Hi"}}}},
        {"type": "message-end", "delta": {"finish_reason": "COMPLETE"}},
    ),
}


# Request sent at 0.5; first event at 0.6, reasoning word at 1.0, text words at 2.0 and 3.5, last event at 3.9.
# The first and last events carry no text -> only the words count, at 1.0, 2.0 and 3.5 (TTFT 0.5, TPOT and ITL
# 1.25), or without reasoning at 2.0 and 3.5 (TTFT 1.5, TPOT and ITL 1.5).
@pytest.mark.parametrize("api_type", SHAPES)
def test_stream_chunks_give_token_times(api_type: str) -> None:
    first, reasoning, text, last = SHAPES[api_type]
    times = [1.0, 2.0, 3.5] if reasoning else [2.0, 3.5]
    ttft, gap = (0.5, 1.25) if reasoning else (1.5, 1.5)
    info = InferenceInfo(
        request_metrics=RequestMetrics(text=Text(input_tokens=5)),
        response_metrics=StreamedResponseMetrics(
            output_tokens=len(times),
            output_token_times=[],
            reasoning_chunks=[json.dumps(reasoning)] if reasoning else [],
            reasoning_chunk_times=[1.0] if reasoning else [],
            response_chunks=[json.dumps(first), json.dumps(text), json.dumps(text).replace("Hi", "you"), json.dumps(last)],
            chunk_times=[0.6, 2.0, 3.5, 3.9],
            server_usage={"completion_tokens": len(times)},
        ),
    )
    metric = RequestLifecycleMetric(scheduled_time=0.0, start_time=0.5, end_time=4.0, request_data="r", info=info, error=None)

    tokenizer = _word_tokenizer()
    assert correct_streamed_response_metrics(metric, tokenizer) is False

    counted = {call.args[0] for call in tokenizer.count_tokens.call_args_list}
    assert counted == ({"hmm", "Hi", "you"} if reasoning else {"Hi", "you"})
    assert isinstance(info.response_metrics, StreamedResponseMetrics)
    assert info.response_metrics.output_token_times == times
    metrics = compute_request_latency_metrics(metric)
    assert metrics["time_to_first_token"] == pytest.approx(ttft)
    assert metrics["time_to_first_output_token"] == pytest.approx(1.5)
    assert metrics["time_per_output_token"] == pytest.approx(gap)
    assert metrics["inter_token_latency"] == pytest.approx(gap)
