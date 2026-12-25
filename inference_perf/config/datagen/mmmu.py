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
"""Configuration for the MMMU dataset loader."""

from typing import List, Optional

from pydantic import Field

from inference_perf.config.common import InsertionPoint, StrictBaseModel


class MMMUConfig(StrictBaseModel):
    """Configuration for the MMMU dataset loader.

    Streams real question+image rows from the public ``MMMU/MMMU`` HuggingFace
    dataset, which has one config per subject. Each request carries the question,
    its answer choices, and every image of the row.

    The loader streams up to ``num_rows`` usable rows into an in-memory pool at
    startup, spread over the subjects, and cycles through that pool on the hot
    request path. The dataset is public, so no HuggingFace token is required.
    """

    hf_dataset_name: str = Field(
        default="MMMU/MMMU",
        description=(
            "HuggingFace dataset identifier, or the path of a local copy with the same layout "
            "(start a relative path with './')."
        ),
    )
    hf_split: str = Field(
        default="validation",
        description="Split to stream.",
    )
    subjects: Optional[List[str]] = Field(
        default=None,
        min_length=1,
        description="MMMU subjects to load, such as 'Art' or 'Clinical_Medicine'. Default: all 30.",
    )
    num_rows: int = Field(
        default=300,
        gt=0,
        description=(
            "Number of usable rows to stream into the in-memory request pool at startup, spread over the subjects. "
            "Caps memory use; the benchmark cycles through this pool."
        ),
    )
    max_images_per_request: int = Field(
        default=7,
        gt=0,
        description="Skip rows with more images than this. Images are never dropped from a row, because the question refers to them.",
    )
    insertion_point: InsertionPoint = Field(
        default=0.0,
        description=(
            "Placement of the image blocks within the prompt text. Float (0=start, 1=end), "
            "a Distribution to sample per request, or an expression string like 'Beta(2, 5)'. Within [0, 1]."
        ),
    )
