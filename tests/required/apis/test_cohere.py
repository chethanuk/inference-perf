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
"""Unit tests for the Cohere v2 envelope: usage counts, finish reason and errors."""

import json

import pytest

from inference_perf.apis.cohere import cohere_failure, cohere_finish_reason, cohere_usage


# Counts come from tokens, then from billed_units for a count tokens lacks. A zero is a count; a bool or a
# string is not.
@pytest.mark.parametrize(
    "usage, expected",
    [
        (
            {
                "tokens": {"input_tokens": 12.0, "output_tokens": 3.0},
                "billed_units": {"input_tokens": 112.0, "output_tokens": 103.0},
            },
            {"prompt_tokens": 12, "completion_tokens": 3},
        ),
        (
            {"tokens": {"input_tokens": 12}, "billed_units": {"input_tokens": 9, "output_tokens": 3}},
            {"prompt_tokens": 12, "completion_tokens": 3},
        ),
        ({"billed_units": {"input_tokens": 9}}, {"prompt_tokens": 9}),
        ({"tokens": {"output_tokens": 0}, "billed_units": {"output_tokens": 7}}, {"completion_tokens": 0}),
        (
            {"tokens": {"input_tokens": 12}, "cached_tokens": 8.0},
            {"prompt_tokens": 12, "prompt_tokens_details": {"cached_tokens": 8}},
        ),
        ({"tokens": {"input_tokens": True, "output_tokens": "3"}}, None),
        ({}, None),
        (None, None),
    ],
    ids=["tokens first", "per-count fallback", "billed only", "zero kept", "cached", "not numbers", "empty", "absent"],
)
def test_cohere_usage(usage: object, expected: object) -> None:
    assert cohere_usage(usage) == expected


# finish_reason is reported as Cohere spells it; absent, null or empty is None.
@pytest.mark.parametrize(
    "result, expected",
    [
        ({"finish_reason": "MAX_TOKENS"}, "MAX_TOKENS"),
        ({"finish_reason": None}, None),
        ({"finish_reason": ""}, None),
        ({}, None),
    ],
)
def test_cohere_finish_reason(result: dict[str, object], expected: object) -> None:
    assert cohere_finish_reason(result) == expected


# An error string, an error object, or finish reason ERROR alone is a failure; COMPLETE without error is not.
@pytest.mark.parametrize(
    "result, message",
    [
        ({"error": "boom"}, "boom"),
        ({"error": {"message": "boom", "code": 500}}, "boom"),
        ({"finish_reason": "ERROR"}, "finish_reason ERROR"),
        ({"finish_reason": "COMPLETE"}, None),
    ],
    ids=["error text", "error object", "ERROR only", "no failure"],
)
def test_cohere_failure(result: dict[str, object], message: object) -> None:
    failure = cohere_failure(result)

    assert (json.loads(failure)["error"]["message"] if failure else None) == message
