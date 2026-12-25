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
"""MMMU dataset loader.

Streams real question+image rows from the public ``MMMU/MMMU`` HuggingFace
dataset. Each request carries the question with its answer choices and all of
the row's images, as ``PreEncodedImageSpec`` blocks holding the dataset's own
bytes. A bounded pool of rows, spread over the subjects, is streamed into memory
at startup and the hot request path cycles through it deterministically.
"""

import ast
import itertools
import logging
import string
from collections import Counter
from collections.abc import Generator, Mapping
from contextlib import closing
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from datasets import Image, load_dataset

from inference_perf.apis.base import InferenceAPIData, LazyLoadInferenceAPIData
from inference_perf.apis.chat import ChatCompletionAPIData, ChatMessage
from inference_perf.config import APIConfig, APIType, DataConfig, MMMUConfig
from inference_perf.payloads import MultimodalSpec, PreEncodedImageSpec
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from inference_perf.utils.dataset import load_dataset_with_deadline

from ..base import DataGenerator, LazyLoadDataMixin
from ..multimodal_sampling import sample_insertion_point
from .encoded_image import ProcessedImage, process_image

logger = logging.getLogger(__name__)

# The dataset has one HuggingFace config per subject and none that joins them.
MMMU_SUBJECTS = (
    "Accounting",
    "Agriculture",
    "Architecture_and_Engineering",
    "Art",
    "Art_Theory",
    "Basic_Medical_Science",
    "Biology",
    "Chemistry",
    "Clinical_Medicine",
    "Computer_Science",
    "Design",
    "Diagnostics_and_Laboratory_Medicine",
    "Economics",
    "Electronics",
    "Energy_and_Power",
    "Finance",
    "Geography",
    "History",
    "Literature",
    "Manage",
    "Marketing",
    "Materials",
    "Math",
    "Mechanical_Engineering",
    "Music",
    "Pharmacy",
    "Physics",
    "Psychology",
    "Public_Health",
    "Sociology",
)

_IMAGE_COLUMNS = tuple(f"image_{i}" for i in range(1, 8))


class _UnusableRow(Exception):
    """A row that cannot become a request. The message is the reason, for the skip count in the log."""


@dataclass(frozen=True)
class _Entry:
    prompt: str
    images: Tuple[ProcessedImage, ...]


class MMMUDataGenerator(DataGenerator, LazyLoadDataMixin):
    """Emits MMMU questions with their real images as pre-encoded blocks.

    A row is sent whole or not at all: its question refers to its images by
    number, so a request with some of them missing would ask something else.
    """

    def __init__(self, api_config: APIConfig, config: DataConfig, tokenizer: Optional[CustomTokenizer]) -> None:
        DataGenerator.__init__(self, api_config, config, tokenizer)

        if config.mmmu is None:
            raise ValueError("mmmu config is required for MMMUDataGenerator")
        self.mmmu_config: MMMUConfig = config.mmmu

        self._pool: List[_Entry] = load_dataset_with_deadline(
            self._build_pool, self.mmmu_config.hf_dataset_name, config.load_timeout
        )
        if not self._pool:
            raise RuntimeError(
                f"MMMU pool is empty: no usable rows found in "
                f"'{self.mmmu_config.hf_dataset_name}' split '{self.mmmu_config.hf_split}'. "
                "Each usable row needs a question, a list of options and at least one JPEG, PNG or WebP image."
            )
        logger.info("Loaded %d MMMU rows into the request pool", len(self._pool))

    def get_supported_apis(self) -> List[APIType]:
        return [APIType.Chat]

    def is_io_distribution_supported(self) -> bool:
        return False

    def is_shared_prefix_supported(self) -> bool:
        return False

    def get_data(self) -> Generator[InferenceAPIData, None, None]:
        for i in itertools.count():
            yield LazyLoadInferenceAPIData(data_index=i)

    def load_lazy_data(self, data: LazyLoadInferenceAPIData) -> InferenceAPIData:
        # Seeded by data_index, so a given index yields the same request in every worker.
        entry = self._pool[data.data_index % len(self._pool)]
        rng = np.random.default_rng(data.data_index)
        # One point for all images of the request, so they stay together and in number order.
        insertion_point = sample_insertion_point(self.mmmu_config.insertion_point, rng)
        images = [
            PreEncodedImageSpec(
                width=width,
                height=height,
                representation=representation,
                image_bytes=image_bytes,
                insertion_point=insertion_point,
            )
            for (image_bytes, width, height, representation) in entry.images
        ]
        return ChatCompletionAPIData(
            messages=[ChatMessage(role="user", content=entry.prompt)],
            multimodal_spec=MultimodalSpec(images=images),
        )

    # -------------------------- pool construction --------------------------

    def _build_pool(self) -> List[_Entry]:
        """Read up to ``num_rows`` usable rows, sharing them out evenly over the subjects.

        One subject is read at a time, up to its share, so only one stream is open.
        If some subjects run out early, the ones with rows left are read again from
        where they stopped until the pool is full or every subject is used up.
        """
        subjects = list(dict.fromkeys(self.mmmu_config.subjects or MMMU_SUBJECTS))
        entries: Dict[str, List[_Entry]] = {subject: [] for subject in subjects}
        rows_read = dict.fromkeys(subjects, 0)
        seen_ids: Set[str] = set()
        skipped: Counter[str] = Counter()
        missing = self.mmmu_config.num_rows

        logger.info("Streaming %d MMMU subjects from '%s' ...", len(subjects), self.mmmu_config.hf_dataset_name)
        while subjects and missing:
            unfinished: List[str] = []
            for position, subject in enumerate(subjects):
                share = -(-missing // (len(subjects) - position))
                if not share:
                    break
                taken = 0
                with closing(self._stream(subject, rows_read[subject])) as rows:
                    for row in rows:
                        rows_read[subject] += 1
                        try:
                            entry = self._row_to_entry(row, seen_ids)
                        except _UnusableRow as reason:
                            skipped[str(reason)] += 1
                            continue
                        entries[subject].append(entry)
                        taken += 1
                        if taken == share:
                            unfinished.append(subject)
                            break
                missing -= taken
            subjects = unfinished

        if skipped:
            logger.info("Skipped MMMU rows: %s", ", ".join(f"{count} {reason}" for reason, count in skipped.items()))
        # One row of each subject in turn, so a short run still mixes the subjects.
        return [entry for turn in itertools.zip_longest(*entries.values()) for entry in turn if entry is not None]

    def _stream(self, subject: str, start: int) -> Generator[Mapping[str, object], None, None]:
        dataset = load_dataset(self.mmmu_config.hf_dataset_name, subject, split=self.mmmu_config.hf_split, streaming=True)
        for name, feature in (dataset.features or {}).items():
            if isinstance(feature, Image):
                # Keep the encoded bytes; decoding here would force a re-encode for the wire.
                dataset = dataset.cast_column(name, Image(decode=False))
        yield from dataset.skip(start) if start else dataset

    def _row_to_entry(self, row: Mapping[str, object], seen_ids: Set[str]) -> _Entry:
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise _UnusableRow("without a question")
        prompt = "\n".join([question, *self._option_lines(row.get("options"))])

        raw_images = [row[name] for name in _IMAGE_COLUMNS if row.get(name) is not None]
        if not raw_images:
            raise _UnusableRow("without an image")
        if len(raw_images) > self.mmmu_config.max_images_per_request:
            raise _UnusableRow("over max_images_per_request")
        images: List[ProcessedImage] = []
        for raw_image in raw_images:
            image = process_image(raw_image)
            if image is None:
                raise _UnusableRow("with an image that is not a readable JPEG, PNG or WebP")
            images.append(image)

        row_id = row.get("id")
        if isinstance(row_id, str) and row_id:
            if row_id in seen_ids:
                raise _UnusableRow("with a repeated id")
            seen_ids.add(row_id)
        return _Entry(prompt=prompt, images=tuple(images))

    @staticmethod
    def _option_lines(options: object) -> List[str]:
        """Return ``(A) text`` lines; an open question has an empty list and gets none.

        The dataset stores the list as its Python literal, such as ``"['Red', 'Blue']"``.
        """
        if isinstance(options, str):
            try:
                options = ast.literal_eval(options)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                options = None
        if not isinstance(options, list) or not all(isinstance(option, str) for option in options):
            raise _UnusableRow("whose options are not a list of strings")
        if len(options) > len(string.ascii_uppercase):
            raise _UnusableRow("with more than 26 options")
        return [f"({letter}) {option}" for letter, option in zip(string.ascii_uppercase, options, strict=False)]
