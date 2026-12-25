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
"""The Cohere v2 envelope: the usage counts, finish reason and errors Cohere's endpoints share.

Nothing here knows about chat, so the embed and rerank shapes can read their replies with it.
"""

import json
from collections.abc import Mapping
from typing import Optional


def _count(block: object, key: str) -> Optional[int]:
    # Cohere types its counts as floats (12.0), so both int and float are accepted.
    value = block.get(key) if isinstance(block, dict) else None
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def cohere_usage(usage: object) -> Optional[dict[str, object]]:
    """Cohere's usage object under the OpenAI key names the reports read, or None if it has no counts.

    ``tokens`` is what the model processed; ``billed_units`` is what the caller is charged for, so it
    is used only for a count that ``tokens`` does not carry.
    """
    if not isinstance(usage, dict):
        return None
    counts: dict[str, object] = {}
    for key, cohere_key in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        count = _count(usage.get("tokens"), cohere_key)
        if count is None:
            count = _count(usage.get("billed_units"), cohere_key)
        if count is not None:
            counts[key] = count
    cached_tokens = _count(usage, "cached_tokens")
    if cached_tokens is not None:
        counts["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return counts or None


def cohere_finish_reason(result: Mapping[str, object]) -> Optional[str]:
    """``finish_reason`` as Cohere spells it: COMPLETE, MAX_TOKENS (chat's ``length``), and so on."""
    reason = result.get("finish_reason")
    return str(reason) if reason else None


def cohere_failure(result: Mapping[str, object]) -> Optional[str]:
    """JSON error payload if a 200 reply reports a failure in ``error`` or as finish reason ERROR, else None.

    ``result`` is a unary body or the ``delta`` of a ``message-end`` event.
    """
    error = result.get("error")
    if not error and cohere_finish_reason(result) != "ERROR":
        return None
    return json.dumps({"error": error if isinstance(error, dict) else {"message": str(error or "finish_reason ERROR")}})
