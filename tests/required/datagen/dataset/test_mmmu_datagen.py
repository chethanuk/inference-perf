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
"""Loader behavior for the MMMU data generator.

Most tests write a small local copy of the dataset (one folder and one config
per subject, encoded images, options stored as a Python literal) and load it
with the real ``datasets`` library, so nothing here touches the network.
"""

import io
import pathlib
import pickle
import socket
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence

import pytest
import yaml
from datasets import Dataset, Features, Image, IterableDataset, Value
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image as PILImage
from PIL.PngImagePlugin import PngInfo

from inference_perf.apis.base import LazyLoadInferenceAPIData
from inference_perf.apis.chat import ChatCompletionAPIData
from inference_perf.config import Config
from inference_perf.datagen.dataset import mmmu_datagen
from inference_perf.datagen.dataset.mmmu_datagen import MMMU_SUBJECTS, MMMUDataGenerator
from inference_perf.payloads import ImageRepresentation, PreEncodedImageSpec

Row = Mapping[str, object]

_FEATURES = Features(
    {
        "id": Value("string"),
        "question": Value("string"),
        "options": Value("string"),
        **{f"image_{i}": Image() for i in range(1, 8)},
    }
)


# _image("GIF", width=4) -> the bytes of a 4x8 GIF. PNG also holds a text chunk that a re-encode would drop.
def _image(fmt: str = "PNG", width: int = 16) -> bytes:
    buf = io.BytesIO()
    text = PngInfo()
    text.add_text("source", "mmmu-test")
    PILImage.new("RGB", (width, 8), (200, 30, 30)).save(buf, format=fmt, **({"pnginfo": text} if fmt == "PNG" else {}))
    return buf.getvalue()


# _row("q", [b1, b2]) -> {"id": "id-q", "question": "q", "options": "[]", "image_1": b1, "image_2": b2, rest None}.
def _row(question: str | None, images: Sequence[bytes], options: str = "[]", row_id: str | None = None) -> Row:
    row: dict[str, object] = dict.fromkeys(_FEATURES)
    row.update({"id": f"id-{question}" if row_id is None else row_id, "question": question, "options": options})
    row.update({f"image_{i}": {"bytes": raw, "path": None} for i, raw in enumerate(images, start=1)})
    return row


# _rows("Art", 2) -> rows asking "Art-0" and "Art-1", one PNG each.
def _rows(subject: str, count: int) -> list[Row]:
    return [_row(f"{subject}-{i}", [_image()]) for i in range(count)]


# {"Art": {"validation": rows}} -> root/Art/validation-00000-of-00001.parquet plus the README that names each config.
def _write_dataset(root: pathlib.Path, subjects: Mapping[str, Mapping[str, Sequence[Row]]]) -> str:
    configs = []
    for subject, splits in subjects.items():
        (root / subject).mkdir(parents=True)
        for split, rows in splits.items():
            columns = {name: [row[name] for row in rows] for name in _FEATURES}
            Dataset.from_dict(columns, features=_FEATURES).to_parquet(root / subject / f"{split}-00000-of-00001.parquet", 100)
        configs.append(
            {"config_name": subject, "data_files": [{"split": split, "path": f"{subject}/{split}-*"} for split in splits]}
        )
    (root / "README.md").write_text(f"---\n{yaml.safe_dump({'configs': configs})}---\n")
    return str(root)


# _generator("/data/copy", num_rows=2) -> a chat generator whose data.mmmu has those two settings.
def _generator(name: str, **mmmu: object) -> MMMUDataGenerator:
    config = Config.model_validate(
        {"api": {"type": "chat"}, "data": {"type": "mmmu", "mmmu": {"hf_dataset_name": name, **mmmu}}}
    )
    return MMMUDataGenerator(config.api, config.data, None)


# _request(gen, 3) -> the chat request a worker builds for index 3.
def _request(gen: MMMUDataGenerator, index: int = 0) -> ChatCompletionAPIData:
    data = gen.load_lazy_data(LazyLoadInferenceAPIData(data_index=index))
    assert isinstance(data, ChatCompletionAPIData)
    return data


# _images(request) -> its image specs, in the order they are sent.
def _images(request: ChatCompletionAPIData) -> list[PreEncodedImageSpec]:
    assert request.multimodal_spec is not None
    return [image for image in request.multimodal_spec.images if isinstance(image, PreEncodedImageSpec)]


# A pool of 2 rows -> ["Art-0", "Art-1"], the prompts in the order they are sent.
def _prompts(gen: MMMUDataGenerator) -> list[str]:
    return [str(_request(gen, i).messages[0].content) for i in range(len(gen._pool))]


# Counts the prompts "Art-0", "Art-1", "Math-0" by subject -> {"Art": 2, "Math": 1}.
def _by_subject(gen: MMMUDataGenerator) -> dict[str, int]:
    return dict(Counter(prompt.rsplit("-", 1)[0] for prompt in _prompts(gen)))


# A question with 2 options and a PNG, JPEG and WebP image -> the text has "(A) Red" and "(B) Blue" below the
# question, and the 3 images go out in number order with the dataset's own bytes.
def test_request_carries_question_options_and_all_images_unchanged(tmp_path: pathlib.Path) -> None:
    raw = [_image("PNG", 16), _image("JPEG", 24), _image("WEBP", 32)]
    row = _row("Which colour is <image 1>?", raw, options="['Red', 'Blue']")
    name = _write_dataset(tmp_path, {"Art": {"validation": [row]}})

    request = _request(_generator(name, subjects=["Art"], insertion_point="Uniform(0, 1)"))
    assert request.messages[0].content == "Which colour is <image 1>?\n(A) Red\n(B) Blue"
    images = _images(request)
    assert [image.image_bytes for image in images] == raw
    assert [image.width for image in images] == [16, 24, 32]
    assert [image.representation for image in images] == [
        ImageRepresentation.PNG,
        ImageRepresentation.JPEG,
        ImageRepresentation.WEBP,
    ]
    assert len({image.insertion_point for image in images}) == 1


# Any list of up to 26 strings, stored as its Python literal, comes back as one "(X) text" line each, in order.
@given(options=st.lists(st.text(), max_size=26))
def test_options_round_trip(options: list[str]) -> None:
    lines = MMMUDataGenerator._option_lines(repr(options))
    assert [line[4:] for line in lines] == options
    assert "".join(line[1] for line in lines) == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(options)]


# A bad row between two good ones is left out and the log says why: a GIF image -> "1 with an image that is not ...".
@pytest.mark.parametrize(
    ("bad_row", "reason"),
    [
        pytest.param(_row(None, [_image()]), "without a question", id="question-missing"),
        pytest.param(_row(" \n", [_image()]), "without a question", id="question-blank"),
        pytest.param(_row("bad", []), "without an image", id="no-image"),
        pytest.param(_row("bad", [_image()] * 3), "over max_images_per_request", id="too-many-images"),
        pytest.param(_row("bad", [_image(), _image("GIF")]), "not a readable JPEG, PNG or WebP", id="second-image-gif"),
        pytest.param(_row("bad", [b"not an image"]), "not a readable JPEG, PNG or WebP", id="broken-image"),
        pytest.param(_row("bad", [_image()], "['A"), "not a list of strings", id="options-cut-short"),
        pytest.param(_row("bad", [_image()], "red or blue"), "not a list of strings", id="options-plain-text"),
        pytest.param(_row("bad", [_image()], "red"), "not a list of strings", id="options-bare-name"),
        pytest.param(_row("bad", [_image()], "{[]: 1}"), "not a list of strings", id="options-unhashable-key"),
        pytest.param(_row("bad", [_image()], "(" * 9999), "not a list of strings", id="options-nested-too-deep"),
        pytest.param(_row("bad", [_image()], "'AB'"), "not a list of strings", id="options-one-string"),
        pytest.param(_row("bad", [_image()], "['A', 2]"), "not a list of strings", id="options-with-a-number"),
        pytest.param(_row("bad", [_image()], repr(["x"] * 27)), "more than 26 options", id="options-over-26"),
        pytest.param(_row("bad", [_image()], row_id="id-good-1"), "with a repeated id", id="repeated-id"),
    ],
)
def test_unusable_row_is_skipped_with_its_reason(
    bad_row: Row, reason: str, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    rows = [_row("good-1", [_image()] * 2), bad_row, _row("good-2", [_image()])]
    name = _write_dataset(tmp_path, {"Art": {"validation": rows}})
    with caplog.at_level("INFO"):
        gen = _generator(name, subjects=["Art"], max_images_per_request=2)
    assert _prompts(gen) == ["good-1", "good-2"]
    skipped = [record.getMessage() for record in caplog.records if "Skipped MMMU rows" in record.getMessage()]
    assert len(skipped) == 1
    assert skipped[0].startswith("Skipped MMMU rows: 1 ")
    assert skipped[0].endswith(reason)


# Two rows with an empty id are both kept: an empty id does not mark a repeat.
def test_rows_without_an_id_are_kept(tmp_path: pathlib.Path) -> None:
    rows = [_row("a", [_image()], row_id=""), _row("b", [_image()], row_id="")]
    gen = _generator(_write_dataset(tmp_path, {"Art": {"validation": rows}}), subjects=["Art"])
    assert _prompts(gen) == ["a", "b"]


# subjects unset, 30 subjects with 11 rows each -> 300 requests, 10 from each subject, the first 30 all different.
def test_default_run_covers_all_30_subjects_evenly(tmp_path: pathlib.Path) -> None:
    gen = _generator(_write_dataset(tmp_path, {subject: {"validation": _rows(subject, 11)} for subject in MMMU_SUBJECTS}))
    assert len(MMMU_SUBJECTS) == 30
    assert _by_subject(gen) == dict.fromkeys(MMMU_SUBJECTS, 10)
    assert [prompt.rsplit("-", 1)[0] for prompt in _prompts(gen)[:30]] == list(MMMU_SUBJECTS)


# Rows per subject on disk and num_rows -> rows taken per subject. A short subject's share goes to the others.
@pytest.mark.parametrize(
    ("available", "num_rows", "expected"),
    [
        pytest.param({"Art": 5, "Math": 5}, 4, {"Art": 2, "Math": 2}, id="even"),
        pytest.param({"Art": 5, "Math": 5}, 5, {"Art": 3, "Math": 2}, id="odd"),
        pytest.param({"Art": 1, "Math": 9}, 6, {"Art": 1, "Math": 5}, id="first-is-short"),
        pytest.param({"Art": 9, "Math": 1}, 6, {"Art": 5, "Math": 1}, id="last-is-short"),
        pytest.param({"Art": 3, "Math": 0, "Music": 9}, 9, {"Art": 3, "Music": 6}, id="one-is-empty"),
        pytest.param({"Art": 2, "Math": 3}, 99, {"Art": 2, "Math": 3}, id="fewer-rows-than-asked"),
        pytest.param({"Art": 5, "Math": 5}, 1, {"Art": 1}, id="fewer-asked-than-subjects"),
    ],
)
def test_num_rows_is_shared_over_the_subjects(
    available: dict[str, int], num_rows: int, expected: dict[str, int], tmp_path: pathlib.Path
) -> None:
    name = _write_dataset(tmp_path, {subject: {"validation": _rows(subject, count)} for subject, count in available.items()})
    gen = _generator(name, subjects=list(available), num_rows=num_rows)
    assert _by_subject(gen) == expected
    assert len(set(_prompts(gen))) == len(gen._pool)


# Rows without an id, Math has 1 and Art is read twice to reach 5 -> Art goes on from row 2 and sends no row again.
def test_a_subject_read_again_goes_on_where_it_stopped(tmp_path: pathlib.Path) -> None:
    rows = {
        subject: [_row(f"{subject}-{i}", [_image()], row_id="") for i in range(count)]
        for subject, count in {"Art": 9, "Math": 1}.items()
    }
    name = _write_dataset(tmp_path, {subject: {"validation": subject_rows} for subject, subject_rows in rows.items()})
    gen = _generator(name, subjects=["Art", "Math"], num_rows=5)
    assert sorted(_prompts(gen)) == ["Art-0", "Art-1", "Art-2", "Art-3", "Math-0"]


# subjects ["Art", "Art", "Math"] and num_rows 4 -> 2 rows of each subject, not a double share of Art.
def test_a_subject_listed_twice_counts_once(tmp_path: pathlib.Path) -> None:
    name = _write_dataset(tmp_path, {subject: {"validation": _rows(subject, 4)} for subject in ("Art", "Math")})
    assert _by_subject(_generator(name, subjects=["Art", "Art", "Math"], num_rows=4)) == {"Art": 2, "Math": 2}


# Three subjects, the last one short so the others are read again -> never more than 1 stream open, 0 at the end.
def test_one_stream_is_open_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    open_streams: list[str] = []
    most_open: list[int] = []

    # _read("Art", 9) yields 9 rows and keeps "Art" in open_streams until it is closed.
    def _read(subject: str, count: int) -> Iterator[Row]:
        open_streams.append(subject)
        most_open.append(len(open_streams))
        try:
            yield from _rows(subject, count)
        finally:
            open_streams.remove(subject)

    # _load("any", "Art", ...) -> a stream of 9 rows; "Music" has only 1.
    def _load(name: str, subject: str, *, split: str, streaming: bool) -> object:
        assert streaming
        count = 1 if subject == "Music" else 9
        return IterableDataset.from_generator(_read, features=_FEATURES, gen_kwargs={"subject": subject, "count": count})

    monkeypatch.setattr(mmmu_datagen, "load_dataset", _load)
    gen = _generator("any", subjects=["Art", "Math", "Music"], num_rows=9)
    assert _by_subject(gen) == {"Art": 4, "Math": 4, "Music": 1}
    assert max(most_open) == 1
    assert open_streams == []


# dev and validation files side by side -> only the rows of the split that was asked for.
@pytest.mark.parametrize("split", ["dev", "validation"])
def test_only_the_chosen_split_is_loaded(split: str, tmp_path: pathlib.Path) -> None:
    splits = {name: [_row(f"{name}-row", [_image()])] for name in ("dev", "validation")}
    gen = _generator(_write_dataset(tmp_path, {"Art": splits}), subjects=["Art"], hf_split=split)
    assert _prompts(gen) == [f"{split}-row"]


# A local copy loads although every connection and name lookup fails, and none is tried.
def test_local_copy_loads_without_a_network(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = _write_dataset(tmp_path, {"Art": {"validation": _rows("Art", 1)}})
    attempts: list[object] = []

    # Stands in for connect() and getaddrinfo(): notes the call and fails like a machine with no network.
    def _no_network(*args: object, **kwargs: object) -> None:
        attempts.append(args)
        raise OSError("network is off")

    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)
    assert _prompts(_generator(name, subjects=["Art"])) == ["Art-0"]
    assert attempts == []


# /tmp/x/missing does not exist -> the error names that path instead of asking the Hub for it.
def test_missing_local_path_is_named_in_the_error(tmp_path: pathlib.Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match=str(missing)):
        _generator(str(missing), subjects=["Art"])


# A split with no usable row -> an error that names the dataset and the split, not an endless empty run.
def test_no_usable_rows_is_an_error(tmp_path: pathlib.Path) -> None:
    name = _write_dataset(tmp_path, {"Art": {"validation": [_row("no picture", [])]}})
    with pytest.raises(RuntimeError, match=f"no usable rows found in '{name}' split 'validation'"):
        _generator(name, subjects=["Art"])


# data.type mmmu without a data.mmmu block -> an error that names the missing block.
def test_missing_mmmu_section_is_an_error() -> None:
    config = Config.model_validate({"api": {"type": "chat"}, "data": {"type": "mmmu"}})
    with pytest.raises(ValueError, match="mmmu config is required"):
        MMMUDataGenerator(config.api, config.data, None)


# api.type completion with header X-Marker: header-value -> refused, because a completion request cannot carry
# images, and the error names the API type but not the request header.
def test_completion_api_is_refused_without_showing_request_headers() -> None:
    api = {"type": "completion", "headers": {"X-Marker": "header-value"}}
    config = Config.model_validate({"api": api, "data": {"type": "mmmu", "mmmu": {}}})
    with pytest.raises(Exception, match="Unsupported API type completion") as error:
        MMMUDataGenerator(config.api, config.data, None)
    assert "header-value" not in str(error.value)


# The generator pickled into a second process gives the same request 5: same prompt, bytes and random image position.
def test_a_worker_copy_builds_the_same_request(tmp_path: pathlib.Path) -> None:
    name = _write_dataset(tmp_path, {"Art": {"validation": _rows("Art", 2)}})
    gen = _generator(name, subjects=["Art"], insertion_point="Uniform(0, 1)")
    copy = pickle.loads(pickle.dumps(gen))
    assert _request(copy, 5) == _request(gen, 5)
    assert _images(_request(gen, 5))[0].insertion_point != _images(_request(gen, 3))[0].insertion_point


# get_data() hands out indexes 0, 1, 2; with 2 rows in the pool, request 2 is row 0 again.
def test_requests_cycle_through_the_pool(tmp_path: pathlib.Path) -> None:
    gen = _generator(_write_dataset(tmp_path, {"Art": {"validation": _rows("Art", 2)}}), subjects=["Art"])
    stream = gen.get_data()
    indexes = [data.data_index for data in (next(stream) for _ in range(3)) if isinstance(data, LazyLoadInferenceAPIData)]
    assert indexes == [0, 1, 2]
    assert [_request(gen, i).messages[0].content for i in indexes] == ["Art-0", "Art-1", "Art-0"]
