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
"""TEI server type: selecting it in the config and waiting on its /health route."""

from inference_perf.config import Config


# server.type "tei" with a base_url -> accepted, and the parsed type is the tei member.
def test_config_accepts_tei() -> None:
    config = Config.model_validate({"server": {"type": "tei", "base_url": "http://localhost:8081"}})
    assert config.server is not None
    assert config.server.type.value == "tei"
