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
"""Local-file audio spec — bytes read from disk at materialization time.

``materialize_audio`` reads ``path`` and sends the bytes unchanged, as an
``input_audio`` chat block or as the ``/v1/audio/*`` multipart file. Only WAV
files are accepted; there is no wire-format selector (MP3 / ...) yet. Realized
``bytes`` reflects the file size.
"""

from typing import Literal

from ..metrics import Audio
from .base import AudioSpec


class LocalFileAudioSpec(AudioSpec):
    """Audio read from a local file path at materialization time."""

    kind: Literal["local_file"] = "local_file"
    path: str

    def get_metrics(self, wire_bytes: int) -> Audio:
        # ``wire_bytes`` is the on-disk file size. ``duration`` is the
        # loader's declared length from manifest metadata — trusted, since
        # we don't decode locally.
        return Audio(bytes=wire_bytes, seconds=self.duration)


__all__ = ["LocalFileAudioSpec"]
