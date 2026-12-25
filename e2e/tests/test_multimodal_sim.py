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
"""
Integration tests for multimodal data generation against llm-d-inference-sim.

These exercise inference-perf end-to-end (datagen -> chat-completions wire
payload -> response -> JSON report) for image / video / audio / mixed
configurations without requiring a GPU or a real VLM. The sim accepts the
OpenAI-compatible content-block payloads that the multimodal datagen emits;
we assert that the report carries the expected per-modality summary blocks.

Real-VLM payload-format validation (vLLM / SGLang acceptance) and perf
alignment with vllm-bench / sglang-bench baselines are out of scope here and
require GPU hardware.

If `llm-d-inference-sim` is not on PATH these tests skip automatically.
"""

import io
from pathlib import Path
from typing import Any, Dict

import pytest
from datasets import Dataset, Features, Image, Value
from PIL import Image as PILImage

from utils.benchmark import run_benchmark_minimal
from utils.llm_d_inference_sim import LLMDInferenceSimRunner
from utils.net import get_free_port
from utils.testdata import extract_tarball

TEST_MODEL_NAME = "google/gemma-3-270m"
TEST_MODEL_TARBALL = "e2e/testdata/models/google_gemma-3-270m.tar.gz"

IMAGE_BLOCK: Dict[str, Any] = {
    "image": {
        "count": {"type": "fixed", "min": 1, "max": 1, "mean": 1},
        "insertion_point": 0.0,
        "resolutions": {"height": 64, "width": 64},
    },
}

VIDEO_BLOCK: Dict[str, Any] = {
    "video": {
        "count": {"type": "fixed", "min": 1, "max": 1, "mean": 1},
        "insertion_point": 0.0,
        "profiles": [
            {
                "profile": {"resolution": {"height": 64, "width": 64}, "frames": 4},
                "weight": 1.0,
            }
        ],
    },
}

AUDIO_BLOCK: Dict[str, Any] = {
    "audio": {
        "count": {"type": "fixed", "min": 1, "max": 1, "mean": 1},
        "insertion_point": 0.0,
        "durations": [{"duration": 1.0, "weight": 1.0}],
    },
}


@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
@pytest.mark.parametrize(
    "case_id,multimodal,expected_modalities",
    [
        pytest.param("image_only", IMAGE_BLOCK, ("image",), id="image_only"),
        pytest.param("video_only", VIDEO_BLOCK, ("video",), id="video_only"),
        pytest.param("audio_only", AUDIO_BLOCK, ("audio",), id="audio_only"),
        pytest.param(
            "mixed",
            {**IMAGE_BLOCK, **VIDEO_BLOCK, **AUDIO_BLOCK},
            ("image", "video", "audio"),
            id="mixed_image_video_audio",
        ),
    ],
)
async def test_multimodal_synthetic_against_sim(case_id: str, multimodal: Dict[str, Any], expected_modalities: tuple) -> None:
    """Run a multimodal synthetic config against the sim and verify the JSON
    report exposes the expected per-modality summary blocks and per-modality
    throughput rates."""
    model_name = TEST_MODEL_NAME
    model_path = extract_tarball(TEST_MODEL_TARBALL)

    rate = 1
    duration = 5

    async with LLMDInferenceSimRunner(model_name, port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            {
                "data": {
                    "type": "synthetic",
                    "input_distribution": {"type": "fixed", "min": 32, "max": 32, "mean": 32},
                    "output_distribution": {"type": "fixed", "min": 16, "max": 16, "mean": 16},
                    "multimodal": multimodal,
                },
                "load": {
                    "type": "constant",
                    # Different rates make the stage reports distinct from the run summary.
                    "stages": [
                        {"rate": rate, "duration": duration},
                        {"rate": 3 * rate, "duration": duration},
                    ],
                    "num_workers": 1,
                },
                "api": {
                    "type": "chat",
                    "streaming": True,
                },
                "server": {
                    "type": "vllm",
                    "model_name": model_name,
                    "base_url": f"http://{sim.host}:{sim.port}",
                    "ignore_eos": True,
                },
                "tokenizer": {
                    "pretrained_model_name_or_path": str(model_path),
                },
                "report": {
                    "request_lifecycle": {
                        "summary": True,
                        "per_stage": True,
                        "per_request": True,
                    },
                },
            }
        )

    assert result.success, f"Benchmark failed for case {case_id}:\n{result.stdout}"
    assert result.reports, f"No reports generated for case {case_id}"

    summary = result.reports.get("summary_lifecycle_metrics.json")
    assert summary, f"Missing summary_lifecycle_metrics.json for case {case_id}"

    successes = summary.get("successes")
    assert successes and successes.get("count", 0) >= 1, (
        f"No successful requests for case {case_id}; sim may have rejected the payload"
    )

    throughput = successes.get("throughput") or {}
    for modality in expected_modalities:
        rate_key = f"{modality}s_per_sec"
        assert rate_key in throughput, f"missing throughput.{rate_key} in summary for case {case_id}"
        assert throughput[rate_key] is not None and throughput[rate_key] > 0, (
            f"throughput.{rate_key} should be > 0 for case {case_id}, got {throughput[rate_key]!r}"
        )

    for modality in expected_modalities:
        block = successes.get(modality)
        assert block, f"missing per-modality block '{modality}' in summary for case {case_id}"
        count = block.get("count")
        assert count and count.get("mean") is not None and count["mean"] > 0, (
            f"{modality}.count.mean should be populated for case {case_id}, got {count!r}"
        )

    assert successes.get("request_size_bytes"), f"request_size_bytes should be present in successes summary for case {case_id}"

    if "image" in expected_modalities:
        for field in ("pixels", "bytes", "aspect_ratio"):
            assert successes["image"].get(field), f"image.{field} missing for case {case_id}"

    if "video" in expected_modalities:
        for field in ("frames", "pixels", "bytes", "aspect_ratio"):
            assert successes["video"].get(field), f"video.{field} missing for case {case_id}"

    if "audio" in expected_modalities:
        for field in ("seconds", "bytes"):
            assert successes["audio"].get(field), f"audio.{field} missing for case {case_id}"

    for stage_id in (0, 1):
        stage = result.reports[f"stage_{stage_id}_lifecycle_metrics.json"]
        stage_successes = stage["successes"]
        assert stage_successes["count"] > 0
        assert stage_successes["count"] < successes["count"]
        partial = result.reports[f"inference-perf.partial.stage_{stage_id}.yaml"]
        aggregate = partial["results"]["request_performance"]["aggregate"]
        requests = aggregate["requests"]
        assert requests["total"] == stage["load_summary"]["count"]
        assert requests["request_size"]["mean"] == pytest.approx(stage_successes["request_size_bytes"]["mean"])
        for modality in expected_modalities:
            rate = aggregate["throughput"][f"{modality}_rate"]["mean"]
            assert rate == pytest.approx(stage_successes["throughput"][f"{modality}s_per_sec"])
            media = requests["multimodal"][modality]
            fields = {"count": "count", "filesize": "bytes"}
            if modality in ("image", "video"):
                fields["aspect_ratio"] = "aspect_ratio"
            if modality == "image":
                fields["pixels"] = "pixels"
            if modality == "video":
                fields["frames"] = "frames"
                # This fixture uses one fixed video profile: 64 x 64, four frames.
                assert media["pixels"]["mean"] == pytest.approx(64 * 64 * 4)
            if modality == "audio":
                fields["duration"] = "seconds"
            for br_field, native_field in fields.items():
                expected = stage_successes[modality][native_field]["mean"]
                assert media[br_field]["mean"] == pytest.approx(expected)


# A local MMMU copy with one 2-image question in "Art" -> every request succeeds and the report counts 2 images each.
@pytest.mark.asyncio
@pytest.mark.skipif(not LLMDInferenceSimRunner.is_available(), reason="local environment missing llm-d-inference-sim")
async def test_mmmu_local_copy_against_sim(tmp_path: Path) -> None:
    images = []
    for size in ((64, 32), (32, 32)):
        buf = io.BytesIO()
        PILImage.new("RGB", size, (200, 30, 30)).save(buf, format="PNG")
        images.append({"bytes": buf.getvalue(), "path": None})
    columns = {
        "id": ["q1"],
        "question": ["Which is wider, <image 1> or <image 2>?"],
        "options": ["['<image 1>', '<image 2>']"],
    }
    columns |= {f"image_{i}": [images[i - 1] if i <= len(images) else None] for i in range(1, 8)}
    features = Features({name: Image() if name.startswith("image_") else Value("string") for name in columns})
    Dataset.from_dict(columns, features=features).to_parquet(tmp_path / "Art" / "validation-00000-of-00001.parquet")
    (tmp_path / "README.md").write_text(
        "---\nconfigs:\n- config_name: Art\n  data_files:\n  - split: validation\n    path: Art/validation-*\n---\n"
    )

    async with LLMDInferenceSimRunner(TEST_MODEL_NAME, port=get_free_port()) as sim:
        result = await run_benchmark_minimal(
            {
                "data": {"type": "mmmu", "mmmu": {"hf_dataset_name": str(tmp_path), "subjects": ["Art"]}},
                "load": {"type": "constant", "stages": [{"rate": 2, "duration": 5}], "num_workers": 1},
                "api": {"type": "chat", "streaming": True},
                "server": {
                    "type": "vllm",
                    "model_name": TEST_MODEL_NAME,
                    "base_url": f"http://{sim.host}:{sim.port}",
                    "ignore_eos": True,
                },
                "tokenizer": {"pretrained_model_name_or_path": str(extract_tarball(TEST_MODEL_TARBALL))},
                "report": {"request_lifecycle": {"summary": True}},
            }
        )

    assert result.success, f"Benchmark failed:\n{result.stdout}"
    assert result.reports
    summary = result.reports["summary_lifecycle_metrics.json"]
    assert summary["successes"]["count"] == 10
    assert summary["failures"]["count"] == 0
    assert summary["successes"]["image"]["count"]["mean"] == 2
