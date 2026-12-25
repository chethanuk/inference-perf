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
"""Turns an image from a HuggingFace dataset row into bytes a request can carry."""

import io
from typing import Optional, Tuple

from PIL import Image as PILImage

from inference_perf.payloads import ImageRepresentation

# A processed image ready to attach: (encoded_bytes, width, height, representation).
ProcessedImage = Tuple[bytes, int, int, ImageRepresentation]

# PIL format name -> wire representation, for verbatim passthrough of encoded
# source bytes. Encoded images in any other format are skipped rather than
# silently re-encoded; extend this map (and ImageRepresentation) to add support.
_WIRE_FORMATS = {
    "JPEG": ImageRepresentation.JPEG,
    "PNG": ImageRepresentation.PNG,
    "WEBP": ImageRepresentation.WEBP,
}


def process_image(img: object) -> Optional[ProcessedImage]:
    """Normalize one dataset image into (bytes, width, height, representation).

    Handles both the undecoded HuggingFace Image form (``{"bytes": ...}``)
    and an already-decoded PIL image. Encoded JPEG/PNG/WEBP bytes pass
    through verbatim (the wire accepts all three), so the request carries
    the real dataset payload at its native resolution. Encoded bytes in any
    other format are skipped (return ``None``) rather than silently
    re-encoded -- add formats to ``_WIRE_FORMATS`` explicitly as needed. An
    already-decoded PIL image has no encoded bytes, so it is encoded once to
    PNG. Per-model resizing is left to the model server, not done here.
    """
    pil: Optional[PILImage.Image] = None
    raw: Optional[bytes] = None
    if isinstance(img, dict) and isinstance(img.get("bytes"), (bytes, bytearray)):
        raw = bytes(img["bytes"])
        try:
            pil = PILImage.open(io.BytesIO(raw))
            pil.load()
        except Exception:
            return None
    elif isinstance(img, PILImage.Image):
        pil = img
    else:
        return None

    if raw is not None:
        # Encoded source bytes: forward verbatim if the wire supports the
        # format, otherwise skip rather than silently re-encode it.
        representation = _WIRE_FORMATS.get((pil.format or "").upper())
        if representation is None:
            return None
    else:
        # A decoded PIL image carries no encoded bytes, so it must be
        # encoded once; PNG is lossless and universally wire-supported.
        representation = ImageRepresentation.PNG
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        raw = buf.getvalue()

    return (raw, pil.width, pil.height, representation)
