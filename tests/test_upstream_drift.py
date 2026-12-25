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
"""The nightly upstream drift job in e2e/upstream_drift.py and its manifest, e2e/upstream_drift.toml."""

import importlib.util
import io
import json
import sys
from collections.abc import Callable
from pathlib import Path
from subprocess import CalledProcessError
from types import ModuleType

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / ".github" / "workflows" / "upstream_drift.yml"

# sim is pinned in its own file, released on GitHub and owned by alice. report is pinned to
# the range >=0.2.1,<0.3, released on PyPI and has no owner yet.
MANIFEST = r"""
[[upstream]]
name = "sim"
releases = "github:org/sim"
pin_file = "sim.nix"
pin = 'version = "([^"]+)"'
owner = "alice"
steps = ["Bump the version.", "Refresh the hash."]

[[upstream]]
name = "report"
releases = "pypi:report"
pin_file = "report.toml"
pin = 'report<[^,]+,>=([^",]+)'
cap = 'report<([^,]+),'
steps = ["Raise the bound."]
"""


# Stands in for every outside call until a test installs a fake, so no test can file a real issue.
def refuse(*args: str, **kwargs: float) -> str:
    raise AssertionError(f"a test reached the real API: {args}")


# Loads e2e/upstream_drift.py by path, since e2e/ is not on this suite's import path, and cuts it
# off from GitHub and PyPI.
@pytest.fixture
def drift(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("upstream_drift", REPO / "e2e" / "upstream_drift.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "gh", refuse)
    monkeypatch.setattr(module, "urlopen", refuse)
    return module


# Stands in for the GitHub CLI and for PyPI. It applies create, edit and close to the issues it
# holds, so a test reads back issues rather than calls.
class FakeUpstreams:
    # sim's latest release is v1.0.0 and report's is 0.2.1. Only alice can be assigned.
    def __init__(self) -> None:
        self.tags = {"org/sim": "v1.0.0"}
        self.pypi = {"https://pypi.org/pypi/report/json": "0.2.1"}
        self.assignable = {"alice"}
        self.failing: set[str] = set()
        self.issues: dict[int, dict[str, str]] = {}
        self.writes = 0

    # Opens an issue with this title. The first one is number 1.
    def seed(self, title: str, assignee: str = "") -> int:
        number = len(self.issues) + 1
        self.issues[number] = {"title": title, "body": "old", "state": "open", "assignee": assignee}
        return number

    # The latest-release lookup of org/sim gives "v1.0.0\n". An unknown repo fails like a 404, and so
    # does every call named in failing, e.g. "list" or "create sim".
    def gh(self, *args: str) -> str:
        if args[0] == "api":
            assert args[2:] == ("--jq", ".tag_name")
            repo = args[1].removeprefix("repos/").removesuffix("/releases/latest")
            if repo not in self.tags:
                raise CalledProcessError(1, ["gh", *args])
            return self.tags[repo] + "\n"
        action, rest = args[1], list(args[2:])
        number = int(rest.pop(0)) if action in {"edit", "close"} else 0
        flags = dict(zip(rest[::2], rest[1::2], strict=True))
        if action == "list":
            return self.list_open(flags)
        self.writes += 1
        if action == "create":
            assert flags.keys() == {"--title", "--body"}, "assigning is its own call, so it cannot stop the issue"
            if f"create {flags['--title'].split()[2]}" in self.failing:
                raise CalledProcessError(1, ["gh", *args])
            number = self.seed(flags["--title"])
            self.issues[number]["body"] = flags["--body"]
            return f"https://github.com/org/repo/issues/{number}\n"
        if action == "close":
            self.issues[number]["state"] = "closed"
        elif action == "edit" and "--add-assignee" in flags:
            if flags["--add-assignee"] not in self.assignable:
                raise CalledProcessError(1, ["gh", *args])
            self.issues[number]["assignee"] = flags["--add-assignee"]
        elif action == "edit":
            self.issues[number].update(title=flags["--title"], body=flags["--body"])
        else:
            raise AssertionError(f"unexpected call {args}")
        return ""

    # The open issues as JSON, e.g. [{"number": 1, "title": "...", "assignees": [{"login": "alice"}]}].
    def list_open(self, flags: dict[str, str]) -> str:
        assert flags == {
            "--app": "github-actions",
            "--state": "open",
            "--limit": "200",
            "--json": "number,title,assignees",
        }
        if "list" in self.failing:
            raise CalledProcessError(1, ["gh", "issue", "list"])
        return json.dumps(
            [
                {"number": n, "title": i["title"], "assignees": [{"login": i["assignee"]}] if i["assignee"] else []}
                for n, i in self.issues.items()
                if i["state"] == "open"
            ]
        )

    # The PyPI JSON document for report, cut down to {"info": {"version": "0.2.1"}}.
    def urlopen(self, url: str, timeout: float) -> io.BytesIO:
        return io.BytesIO(json.dumps({"info": {"version": self.pypi[url]}}).encode())


# A checkout with sim pinned at 0.6.1 (latest v1.0.0) and report pinned at 0.2.1 (latest 0.2.1).
@pytest.fixture
def upstreams(drift: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeUpstreams:
    (tmp_path / "sim.nix").write_text('version = "0.6.1";\n')
    (tmp_path / "report.toml").write_text('"report<0.3,>=0.2.1",\n')
    (tmp_path / "manifest.toml").write_text(MANIFEST)
    fake = FakeUpstreams()
    monkeypatch.setattr(drift, "ROOT", tmp_path)
    monkeypatch.setattr(drift, "MANIFEST", tmp_path / "manifest.toml")
    monkeypatch.setattr(drift, "gh", fake.gh)
    monkeypatch.setattr(drift, "urlopen", fake.urlopen)
    return fake


# Every entry in the real manifest finds a version in its pin file, e.g. flake.nix gives 1.0.0.
# Moving or rewriting a pin file fails here instead of blinding the nightly job.
def test_every_manifest_entry_resolves_to_a_pin(drift: ModuleType) -> None:
    entries = drift.load_manifest()
    pins = {entry.name: drift.read_pin(entry) for entry in entries}
    assert len(pins) == len(entries), "names must be unique, the job finds its issues by them"
    assert all(drift.version_key(pin) for pin in pins.values())


# Only llmd-benchmark-report is pinned to a range, >=0.2.2,<0.3, and its cap is above its pin.
def test_the_one_real_range_has_a_cap_above_its_pin(drift: ModuleType) -> None:
    [entry] = [entry for entry in drift.load_manifest() if entry.cap]
    assert entry.name == "llmd-benchmark-report"
    assert drift.version_key(drift.read_cap(entry)) > drift.version_key(drift.read_pin(entry))


# The eight rows of the issue's table, each with its release source and pin file. The two converter
# tools read their pins from versions.py.
def test_manifest_covers_every_pinned_upstream(drift: ModuleType) -> None:
    assert {entry.name: (entry.releases, entry.pin_file) for entry in drift.load_manifest()} == {
        "llm-d-inference-sim": ("github:llm-d/llm-d-inference-sim", "flake.nix"),
        "vllm bench serve": ("github:vllm-project/vllm", "inference_perf/tools/convert/versions.py"),
        "aiperf profile": ("github:ai-dynamo/aiperf", "inference_perf/tools/convert/versions.py"),
        "vLLM CPU image": ("github:vllm-project/vllm", "e2e/vllm_releases.txt"),
        "vLLM multimodal image": ("github:vllm-project/vllm", "e2e/vllm_multimodal_releases.txt"),
        "transformers": ("github:huggingface/transformers", "pyproject.toml"),
        "guidellm": ("github:vllm-project/guidellm", "e2e/guidellm_requirements.in"),
        "llmd-benchmark-report": ("pypi:llmd-benchmark-report", "pyproject.toml"),
    }


# Every row says how to update. Only the two converter rows have a person who agreed to own them.
def test_manifest_rows_have_steps_and_only_agreed_owners(drift: ModuleType) -> None:
    entries = drift.load_manifest()
    assert all(entry.steps for entry in entries)
    assert {entry.name: entry.owner for entry in entries if entry.owner} == {
        "vllm bench serve": "rishabhsinha17",
        "aiperf profile": "rishabhsinha17",
    }


# sim is pinned at 0.6.1 with v1.0.0 out and no issue yet. It gets one issue with the release notes
# link, both steps and the owner. report is current, so it gets none.
def test_files_one_issue_for_an_upstream_that_is_behind(drift: ModuleType, upstreams: FakeUpstreams) -> None:
    assert drift.main(["--apply"]) == 0
    assert [issue["title"] for issue in upstreams.issues.values()] == ["[chore] Update sim (pinned 0.6.1, latest v1.0.0)"]
    assert upstreams.issues[1]["assignee"] == "alice"
    for text in ("https://github.com/org/sim/releases/tag/v1.0.0", "Bump the version.", "Refresh the hash.", "sim.nix"):
        assert text in upstreams.issues[1]["body"]


# Two nights with nothing new upstream. The first creates and assigns one issue, the second writes
# nothing.
def test_a_second_run_changes_nothing(drift: ModuleType, upstreams: FakeUpstreams) -> None:
    drift.main(["--apply"])
    assert upstreams.writes == 2
    assert drift.main(["--apply"]) == 0
    assert upstreams.writes == 2


# v1.1.0 ships while the v1.0.0 issue is open. The same issue gets the new title and link.
def test_edits_the_open_issue_when_a_newer_release_ships(drift: ModuleType, upstreams: FakeUpstreams) -> None:
    drift.main(["--apply"])
    upstreams.tags["org/sim"] = "v1.1.0"
    assert drift.main(["--apply"]) == 0
    assert list(upstreams.issues) == [1]
    assert upstreams.issues[1]["title"] == "[chore] Update sim (pinned 0.6.1, latest v1.1.0)"
    assert "releases/tag/v1.1.0" in upstreams.issues[1]["body"]


# The pin moves to 1.0.0 (the latest is v1.0.0) or past it to 1.0.1. The issue closes.
@pytest.mark.parametrize("pin", ["1.0.0", "1.0.1"])
def test_closes_the_issue_when_the_pin_catches_up(
    drift: ModuleType, upstreams: FakeUpstreams, tmp_path: Path, pin: str
) -> None:
    drift.main(["--apply"])
    (tmp_path / "sim.nix").write_text(f'version = "{pin}";\n')
    assert drift.main(["--apply"]) == 0
    assert upstreams.issues[1]["state"] == "closed"


# An open issue for "sim image" while only "sim" is behind. It is left alone and sim gets its own.
def test_leaves_an_issue_for_a_longer_name_alone(drift: ModuleType, upstreams: FakeUpstreams) -> None:
    other = upstreams.seed("[chore] Update sim image (pinned 0.1.0, latest v0.2.0)")
    drift.main(["--apply"])
    assert upstreams.issues[other]["body"] == "old"
    assert len(upstreams.issues) == 2


# report accepts >=0.2.1,<0.3, so 0.2.9 on PyPI needs no change here and files nothing.
def test_a_release_inside_the_pinned_range_is_not_behind(drift: ModuleType, upstreams: FakeUpstreams) -> None:
    upstreams.tags["org/sim"] = "v0.6.1"
    upstreams.pypi["https://pypi.org/pypi/report/json"] = "0.2.9"
    assert drift.main(["--apply"]) == 0
    assert upstreams.issues == {}


# 0.3 and 0.3.0 are the first releases outside >=0.2.1,<0.3. Each files an unassigned issue that links
# its PyPI page and says that the row has no owner.
@pytest.mark.parametrize("latest", ["0.3", "0.3.0"])
def test_a_release_past_the_pinned_range_is_behind(drift: ModuleType, upstreams: FakeUpstreams, latest: str) -> None:
    upstreams.tags["org/sim"] = "v0.6.1"
    upstreams.pypi["https://pypi.org/pypi/report/json"] = latest
    assert drift.main(["--apply"]) == 0
    assert [issue["title"] for issue in upstreams.issues.values()] == [
        f"[chore] Update report (pinned 0.2.1, latest {latest})"
    ]
    assert upstreams.issues[1]["assignee"] == ""
    assert "no owner" in upstreams.issues[1]["body"].lower()
    assert f"https://pypi.org/project/report/{latest}/" in upstreams.issues[1]["body"]


# report has an issue for 0.3.0 while pinned <0.3. The range moves to <0.4, so the issue closes.
def test_closes_the_issue_when_the_range_takes_the_release_in(
    drift: ModuleType, upstreams: FakeUpstreams, tmp_path: Path
) -> None:
    upstreams.tags["org/sim"] = "v0.6.1"
    upstreams.pypi["https://pypi.org/pypi/report/json"] = "0.3.0"
    drift.main(["--apply"])
    (tmp_path / "report.toml").write_text('"report<0.4,>=0.2.1",\n')
    assert drift.main(["--apply"]) == 0
    assert upstreams.issues[1]["state"] == "closed"


# GitHub refuses alice as an assignee. The issue is still filed, and the run exits 1 naming sim. Once
# she can be assigned, the next run puts her on the same issue.
def test_an_owner_who_cannot_be_assigned_does_not_stop_the_issue(
    drift: ModuleType, upstreams: FakeUpstreams, capsys: pytest.CaptureFixture[str]
) -> None:
    upstreams.assignable.clear()
    assert drift.main(["--apply"]) == 1
    assert "::error::sim: " in capsys.readouterr().out
    assert [issue["assignee"] for issue in upstreams.issues.values()] == [""]
    upstreams.assignable.add("alice")
    assert drift.main(["--apply"]) == 0
    assert [issue["assignee"] for issue in upstreams.issues.values()] == ["alice"]


# carol took the open sim issue over from alice. The job leaves her on it and writes nothing.
def test_keeps_an_assignee_set_by_hand(drift: ModuleType, upstreams: FakeUpstreams) -> None:
    upstreams.seed("[chore] Update sim (pinned 0.6.1, latest v1.0.0)", assignee="carol")
    assert drift.main(["--apply"]) == 0
    assert upstreams.writes == 0


# Five ways to break sim: its release lookup, or its pin file in the checkout at root.
FAULTS: dict[str, Callable[[FakeUpstreams, Path], object]] = {
    "no release": lambda fake, root: fake.tags.clear(),
    "tag is not a version": lambda fake, root: fake.tags.update({"org/sim": "nightly"}),
    "pin file moved": lambda fake, root: (root / "sim.nix").unlink(),
    "pin not in file": lambda fake, root: (root / "sim.nix").write_text("nothing here\n"),
    "two different pins": lambda fake, root: (root / "sim.nix").write_text('version = "0.6.1";\nversion = "2.0.0";\n'),
}


# sim has an open issue and then breaks while report is behind. report is still filed, sim's issue is
# neither closed nor edited, and the run exits 1 naming sim.
@pytest.mark.parametrize("fault", list(FAULTS))
def test_one_broken_upstream_does_not_stop_the_rest(
    drift: ModuleType, upstreams: FakeUpstreams, tmp_path: Path, capsys: pytest.CaptureFixture[str], fault: str
) -> None:
    title = "[chore] Update sim (pinned 0.5.0, latest v0.6.0)"
    upstreams.seed(title)
    upstreams.pypi["https://pypi.org/pypi/report/json"] = "0.3.0"
    FAULTS[fault](upstreams, tmp_path)
    assert drift.main(["--apply"]) == 1
    assert upstreams.issues[1] == {"title": title, "body": "old", "state": "open", "assignee": ""}
    assert [issue["title"].split()[2] for issue in upstreams.issues.values()] == ["sim", "report"]
    assert "::error::sim: " in capsys.readouterr().out


# report loses its upper bound: "report>=0.2.1" has nothing for its cap to match. That is an error
# and not an upstream without a cap, so nothing is filed for it.
def test_a_cap_that_matches_nothing_is_an_error(
    drift: ModuleType, upstreams: FakeUpstreams, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(manifest.read_text().replace("report<[^,]+,>=", "report>="))
    (tmp_path / "report.toml").write_text('"report>=0.2.1",\n')
    upstreams.tags["org/sim"] = "v0.6.1"
    upstreams.pypi["https://pypi.org/pypi/report/json"] = "0.3.0"
    assert drift.main(["--apply"]) == 1
    assert upstreams.issues == {}
    assert "::error::report: " in capsys.readouterr().out


# GitHub refuses to create sim's issue. report is behind too and is still filed.
def test_a_failed_create_does_not_stop_the_rest(
    drift: ModuleType, upstreams: FakeUpstreams, capsys: pytest.CaptureFixture[str]
) -> None:
    upstreams.failing.add("create sim")
    upstreams.pypi["https://pypi.org/pypi/report/json"] = "0.3.0"
    assert drift.main(["--apply"]) == 1
    assert [issue["title"].split()[2] for issue in upstreams.issues.values()] == ["report"]
    assert "::error::sim: " in capsys.readouterr().out


# The open issues cannot be read, so the job cannot tell a new issue from a duplicate. It exits 1 and
# writes nothing.
def test_an_unreadable_issue_list_writes_nothing(drift: ModuleType, upstreams: FakeUpstreams) -> None:
    upstreams.failing.add("list")
    assert drift.main(["--apply"]) == 1
    assert upstreams.writes == 0


# Without --apply, sim with no issue, with an issue for v0.9.0, and with a pin that caught up prints
# create, edit and close. GitHub is left untouched each time.
@pytest.mark.parametrize(
    ("open_title", "pin", "expected"),
    [
        ("", "0.6.1", "create: [chore] Update sim (pinned 0.6.1, latest v1.0.0)"),
        (
            "[chore] Update sim (pinned 0.6.1, latest v0.9.0)",
            "0.6.1",
            "edit: [chore] Update sim (pinned 0.6.1, latest v1.0.0)",
        ),
        (
            "[chore] Update sim (pinned 0.6.1, latest v1.0.0)",
            "1.0.0",
            "close: [chore] Update sim (pinned 0.6.1, latest v1.0.0)",
        ),
    ],
    ids=["create", "edit", "close"],
)
def test_a_plain_run_only_prints(
    drift: ModuleType,
    upstreams: FakeUpstreams,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    open_title: str,
    pin: str,
    expected: str,
) -> None:
    if open_title:
        upstreams.seed(open_title)
    (tmp_path / "sim.nix").write_text(f'version = "{pin}";\n')
    assert drift.main([]) == 0
    assert upstreams.writes == 0
    assert expected in capsys.readouterr().out


# A tag list with v0.33.0, v0.26.0 and latest, and v0.40.0 only in a comment, is pinned at v0.33.0.
def test_a_tag_list_is_pinned_at_its_newest_tag(drift: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = next(entry for entry in drift.load_manifest() if entry.name == "vLLM CPU image")
    monkeypatch.setattr(drift, "ROOT", tmp_path)
    (tmp_path / "e2e").mkdir()
    (tmp_path / entry.pin_file).write_text("# not v0.40.0\nv0.33.0\nv0.26.0\nlatest\n")
    assert drift.read_pin(entry) == "v0.33.0"


# Older version first. 0.9 comes before 0.10, and vLLM has shipped .post releases.
@pytest.mark.parametrize(("older", "newer"), [("v0.9.0", "0.10.0"), ("0.8.5", "v0.8.5.post1"), ("1.0", "1.0.1")])
def test_version_order(drift: ModuleType, older: str, newer: str) -> None:
    assert drift.version_key(older) < drift.version_key(newer)


# 1.0 and v1.0.0 are the same release, so neither is behind the other.
def test_equal_versions(drift: ModuleType) -> None:
    assert drift.version_key("1.0") == drift.version_key("v1.0.0")


# The workflow has a schedule and a manual start, is skipped on forks, and runs the script with
# --apply on a token that can write issues and nothing else.
def test_workflow_is_scheduled_and_never_runs_on_a_fork() -> None:
    # YAML reads the bare key `on` as True.
    workflow = yaml.safe_load(WORKFLOW.read_text())
    assert workflow[True]["schedule"]
    assert "workflow_dispatch" in workflow[True]
    assert workflow["permissions"] == {"contents": "read", "issues": "write"}
    [job] = workflow["jobs"].values()
    assert job["if"] == "github.repository == 'kubernetes-sigs/inference-perf'"
    assert "permissions" not in job, "a job-level block would replace the one above"
    [step] = [step for step in job["steps"] if "upstream_drift.py" in step.get("run", "")]
    assert step["run"].strip() == "python e2e/upstream_drift.py --apply"
    assert step["env"] == {"GH_TOKEN": "${{ github.token }}"}
