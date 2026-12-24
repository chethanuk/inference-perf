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
"""Validity rules for the MMMU ``data:`` block (``Config.data.mmmu``)."""

import pytest
from pydantic import ValidationError

from inference_perf.config import Config, DataGenType


# {"mmmu": {}} -> public dataset, validation split, all subjects, 300 rows, up to 7 images placed first.
def test_mmmu_defaults() -> None:
    config = Config.model_validate({"data": {"type": "mmmu", "mmmu": {}}})
    assert config.data.type == DataGenType.MMMU
    assert config.data.mmmu is not None
    assert config.data.mmmu.model_dump() == {
        "hf_dataset_name": "MMMU/MMMU",
        "hf_split": "validation",
        "subjects": None,
        "num_rows": 300,
        "max_images_per_request": 7,
        "insertion_point": 0.0,
    }


# Each bad value is refused with an error at its own field: {"num_rows": 0} -> error at data.mmmu.num_rows.
@pytest.mark.parametrize(
    ("field", "value"),
    [("subjects", []), ("num_rows", 0), ("max_images_per_request", 0), ("insertion_point", 1.5), ("no_such_field", 1)],
)
def test_mmmu_rejects_bad_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError) as error:
        Config.model_validate({"data": {"type": "mmmu", "mmmu": {field: value}}})
    assert error.value.errors()[0]["loc"][:3] == ("data", "mmmu", field)
