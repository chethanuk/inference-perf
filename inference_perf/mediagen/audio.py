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
"""Shared audio spec materialization for chat and audio endpoints.

Kept in one place so wiring another ``AudioSpec`` variant enables it across
both ``input_audio`` chat content parts and the ``/v1/audio/*`` multipart
endpoints at once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from inference_perf.mediagen.synthesis import generate_wav_bytes
from inference_perf.payloads import Audio, AudioSpecUnion, LocalFileAudioSpec, SyntheticAudioSpec


@dataclass(frozen=True)
class MaterializedAudio:
    """Wire audio bytes paired with format metadata and post-flight metrics."""

    content: bytes
    audio_format: str
    content_type: str
    filename: str
    metrics: Audio


def materialize_audio(spec: AudioSpecUnion) -> MaterializedAudio:
    """Materialize wire bytes and metrics for one audio spec.

    ``SyntheticAudioSpec`` and ``LocalFileAudioSpec`` (WAV files only) are
    wired today; pre-encoded and remote variants raise ``TypeError`` until
    their materializer branches land.
    """
    if isinstance(spec, SyntheticAudioSpec):
        # WAV generation is deterministic by duration (silent samples), so no
        # RNG is involved.
        wav_bytes = generate_wav_bytes(spec.duration)
    elif isinstance(spec, LocalFileAudioSpec):
        wav_bytes = Path(spec.path).read_bytes()
        # The request labels these bytes as WAV, so another format would be sent mislabelled.
        if wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
            raise ValueError(f"Local audio file is not a WAV file: {spec.path}")
    else:
        raise TypeError(f"Unwired AudioSpec subclass: {type(spec).__name__}")
    return MaterializedAudio(
        content=wav_bytes,
        audio_format="wav",
        content_type="audio/wav",
        filename="audio.wav",
        metrics=spec.get_metrics(len(wav_bytes)),
    )
