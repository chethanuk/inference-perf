# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Audio and video content parts in the shapes traces record them and requests send them.

- OTel GenAI ``blob``, ``uri`` and ``file`` parts with an ``audio`` or ``video`` modality. Trace
  ingest normalizes every recorded clip to one of these.
- OpenAI content parts, the shape requests carry: ``input_audio`` for inline audio, ``video_url``
  for video, and ``audio_url`` for audio sent by URL.

The functions here also take the image shapes of :mod:`inference_perf.apis.image_parts`, so one
check covers every modality a replayed request can carry.
"""

import base64
import binascii
import hashlib
from typing import Dict, Optional

from inference_perf.apis.image_parts import image_digest, is_image_part, split_data_url, to_openai_image, to_otel_part

# ``input_audio.format`` for the audio subtypes whose name differs from it.
_AUDIO_FORMATS = {"mpeg": "mp3", "wave": "wav"}


def media_modality(part: object) -> Optional[str]:
    """``"image"``, ``"audio"`` or ``"video"`` for a media content part, None for anything else."""
    if not isinstance(part, dict):
        return None
    part_type = part.get("type")
    if part_type in ("input_audio", "audio_url"):
        return "audio"
    if part_type == "video_url":
        return "video"
    if part_type in ("blob", "uri", "file"):
        modality = part.get("modality") or str(part.get("mime_type") or "").lower().split("/", 1)[0]
        if modality in ("audio", "video"):
            return str(modality)
    return "image" if is_image_part(part) else None


def to_otel_media(part: Dict[str, object]) -> Dict[str, object]:
    """A media part in any of the shapes above, as an OTel ``blob`` / ``uri`` / ``file`` part.

    A clip with neither bytes nor a URL becomes a ``file`` part, which counts as missing.
    """
    modality = media_modality(part)
    if modality not in ("audio", "video"):
        return to_otel_part(part)
    part_type = str(part.get("type"))
    if part_type in ("blob", "file"):
        return part
    if part_type == "input_audio":
        audio = part.get("input_audio")
        audio = audio if isinstance(audio, dict) else {}
        subtype = audio.get("format") or "wav"
        return {"type": "blob", "modality": "audio", "mime_type": f"audio/{subtype}", "content": audio.get("data")}
    source = part.get(part_type)
    url = source.get("url") if isinstance(source, dict) else source
    data_url = split_data_url(url) if isinstance(url, str) else None
    if data_url:
        return {"type": "blob", "modality": modality, "mime_type": data_url[0], "content": data_url[1]}
    # Only an address can be fetched. A tracing tool may leave a placeholder where the URL was.
    if isinstance(url, str) and "://" in url:
        return {"type": "uri", "modality": modality, "uri": url}
    return {"type": "file", "modality": modality, "file_id": part.get("file_id") or url}


def media_bytes(part: Dict[str, object]) -> Optional[str]:
    """An audio or video part's base64 payload, or None when it holds none.

    A placeholder left by a tracing tool is not valid base64, so it is never sent as a clip.
    """
    clip = to_otel_media(part)
    content = clip.get("content")
    if not isinstance(content, str):
        return None
    data = "".join(content.split())
    # vLLM takes a ``video/jpeg`` video as base64 frames separated by commas.
    mime_type = str(clip.get("mime_type")).lower().split(";", 1)[0].strip()
    frames = data.split(",") if mime_type == "video/jpeg" else [data]
    # The bare redaction marker happens to be valid base64.
    if any(frame.upper() == "REDACTED" for frame in frames):
        return None
    try:
        return data if all(base64.b64decode(frame, validate=True) for frame in frames) else None
    except (binascii.Error, ValueError):
        return None


def to_openai_media(part: Dict[str, object]) -> Optional[Dict[str, object]]:
    """Convert a media part in any of the shapes above to the OpenAI part a request sends.

    Returns None when the part carries no media to send.
    """
    modality = media_modality(part)
    if modality not in ("audio", "video"):
        return to_openai_image(part)
    part = to_otel_media(part)
    data = media_bytes(part)
    if data is None:
        url = part.get("uri")
        return {"type": f"{modality}_url", f"{modality}_url": {"url": url}} if url else None
    mime_type = str(part.get("mime_type") or "").lower().split(";", 1)[0].strip()
    if modality == "video":
        return {"type": "video_url", "video_url": {"url": f"data:{mime_type or 'video/mp4'};base64,{data}"}}
    subtype = mime_type.partition("/")[2].removeprefix("x-") or "wav"
    audio_format = _AUDIO_FORMATS.get(subtype, subtype)
    # Servers such as SGLang reject any other ``input_audio`` format, but take it as a data URL.
    if audio_format not in ("wav", "mp3"):
        return {"type": "audio_url", "audio_url": {"url": f"data:{mime_type};base64,{data}"}}
    return {"type": "input_audio", "input_audio": {"data": data, "format": audio_format}}


def media_digest(part: Dict[str, object]) -> str:
    """A short, stable identity for a media part, for comparing messages without its bytes."""
    modality = media_modality(part)
    if modality not in ("audio", "video"):
        return image_digest(part)
    part = to_otel_media(part)
    source = media_bytes(part) or part.get("uri") or part.get("content") or part.get("file_id") or ""
    return f"[{modality}:{hashlib.sha256(str(source).encode('utf-8', 'replace')).hexdigest()[:16]}]"


def count_missing_media(value: object, modality: str) -> int:
    """Count audio or video clips a trace no longer carries: parts without bytes or a URL, and
    Langfuse media tokens left in text.

    Tool-call arguments are skipped, since they are model output rather than content.
    """
    if isinstance(value, str):
        return value.lower().count(f"@@@langfusemedia:type={modality}/")
    if isinstance(value, list):
        return sum(count_missing_media(item, modality) for item in value)
    if not isinstance(value, dict):
        return 0
    if media_modality(value) == modality:
        return 0 if to_openai_media(value) else 1
    return sum(count_missing_media(item, modality) for key, item in value.items() if key != "arguments")
