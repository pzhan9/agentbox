# Copyright (c) Meta Platforms, Inc. and affiliates.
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

"""Tests for per-container cgroup limits under a delegated cgroup root."""

from __future__ import annotations

import errno
import os
import subprocess
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _endpoints import endpoint_method
from agentbox.actors import container as container_mod
from agentbox.actors.container import (
    _ContainerActor,
    _create_container_cgroup,
    _delegated_cgroup_root,
    _remove_container_cgroup,
    _wrap_in_cgroup,
    ApptainerCgroupOptions,
    ApptainerOptions,
    Container,
)

_GIB = 1024**3
_real_rmdir = os.rmdir


def _cgroupfs_rmdir(path: str) -> None:
    """Remove a directory with its files, as rmdir does on cgroupfs."""
    for entry in os.scandir(path):
        if entry.is_file():
            os.remove(entry.path)
    _real_rmdir(path)


class TestCgroupOptions:
    def test_limit_files(self) -> None:
        cgroup = ApptainerCgroupOptions(memory="3G", memory_swap="3G", cpus=0.5)

        assert cgroup.limit_files() == {
            "cpu.max": "50000 100000",
            "memory.max": str(3 * _GIB),
            "memory.swap.max": "0",
        }
        assert cgroup.required_controllers() == ("cpu", "memory")

    @pytest.mark.parametrize(
        ("size", "expected"),
        [
            ("512M", 512 * 1024**2),
            ("2GiB", 2 * _GIB),
            ("1024", 1024),
            ("1.5g", 3 * _GIB // 2),
        ],
    )
    def test_size_units(self, size: str, expected: int) -> None:
        assert ApptainerCgroupOptions(memory=size).limit_files() == {
            "memory.max": str(expected)
        }

    def test_unlimited_swap(self) -> None:
        files = ApptainerCgroupOptions(memory="1G", memory_swap="-1").limit_files()

        assert files["memory.swap.max"] == "max"

    def test_swap_beyond_memory(self) -> None:
        files = ApptainerCgroupOptions(memory="1G", memory_swap="3G").limit_files()

        assert files["memory.swap.max"] == str(2 * _GIB)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"memory": "lots"},
            {"memory": "0"},
            {"memory_swap": "1G"},
            {"memory_swap": "-1"},
            {"memory": "2G", "memory_swap": "1G"},
            {"cpus": 0},
            {"cpus": -1.0},
            {"cpus": float("nan")},
            {"cpus": True},
        ],
    )
    def test_rejects_invalid_limits(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            ApptainerCgroupOptions(**kwargs)  # type: ignore[arg-type]

    def test_not_rendered_as_apptainer_flags(self) -> None:
        options = ApptainerOptions(cgroup=ApptainerCgroupOptions(memory="1G", cpus=1))

        assert options.to_start_args() == ApptainerOptions().to_start_args()
        assert options.to_exec_args() == ApptainerOptions().to_exec_args()


@pytest.fixture
def cgroupfs(tmp_path, monkeypatch):
    """A fake cgroup v2 tree whose worker sits in ``<root>/delegated/init.scope``.

    ``rmdir`` removes a directory with its files, as on cgroupfs, where
    interface files never keep a cgroup from being removed.
    """
    root = tmp_path / "cgroup"
    delegated = root / "job" / "delegated"
    (delegated / "init.scope").mkdir(parents=True)
    (delegated / "cgroup.controllers").write_text("cpuset cpu memory\n")
    (delegated / "cgroup.subtree_control").write_text("cpuset cpu\n")
    monkeypatch.setattr(container_mod, "_CGROUP_ROOT", str(root))
    monkeypatch.setattr(
        container_mod,
        "_current_cgroup_dir",
        lambda: str(delegated / "init.scope"),
    )
    monkeypatch.delenv("SLURM_CGROUP_DELEGATED_DIR", raising=False)
    monkeypatch.setattr(container_mod.os, "rmdir", _cgroupfs_rmdir)
    return delegated


class TestDelegatedRoot:
    def test_parent_of_init_scope(self, cgroupfs) -> None:
        assert _delegated_cgroup_root() == str(cgroupfs)

    def test_slurm_variable(self, cgroupfs, monkeypatch) -> None:
        monkeypatch.setenv("SLURM_CGROUP_DELEGATED_DIR", str(cgroupfs))

        assert _delegated_cgroup_root() == str(cgroupfs)

    def test_slurm_variable_must_contain_worker(
        self, cgroupfs, monkeypatch, tmp_path
    ) -> None:
        monkeypatch.setenv("SLURM_CGROUP_DELEGATED_DIR", str(tmp_path / "cgroup" / "x"))

        with pytest.raises(RuntimeError, match="does not contain"):
            _delegated_cgroup_root()

    def test_non_delegated_worker_names_the_slurm_opt_in(
        self, cgroupfs, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            container_mod, "_current_cgroup_dir", lambda: str(cgroupfs / "task_0")
        )

        with pytest.raises(RuntimeError, match="SLURM_CGROUP_DELEGATE=1"):
            _delegated_cgroup_root()

    def test_requires_cgroup_v2(self, monkeypatch) -> None:
        monkeypatch.setattr(container_mod, "_current_cgroup_dir", lambda: None)

        with pytest.raises(RuntimeError, match="cgroup v2"):
            _delegated_cgroup_root()

    def test_requires_writable_root(self, cgroupfs, monkeypatch) -> None:
        monkeypatch.setattr(container_mod.os, "access", lambda path, mode: False)

        with pytest.raises(RuntimeError, match="not writable"):
            _delegated_cgroup_root()


class TestCreateAndRemove:
    def test_creates_cgroup_with_limits(self, cgroupfs) -> None:
        leaf = _create_container_cgroup(
            "box", ApptainerCgroupOptions(memory="256M", memory_swap="256M", cpus=1)
        )

        box = cgroupfs / "box"
        assert leaf == str(box / "init.scope")
        assert os.path.isdir(leaf)
        assert (box / "memory.max").read_text() == f"{256 * 1024**2}\n"
        assert (box / "memory.swap.max").read_text() == "0\n"
        assert (box / "cpu.max").read_text() == "100000 100000\n"
        # cpu was already enabled; memory is enabled for the children.
        assert (cgroupfs / "cgroup.subtree_control").read_text() == "+memory\n"

    def test_missing_controller(self, cgroupfs) -> None:
        (cgroupfs / "cgroup.controllers").write_text("cpuset\n")

        with pytest.raises(RuntimeError, match="cpu are not available"):
            _create_container_cgroup("box", ApptainerCgroupOptions(cpus=1))
        assert not (cgroupfs / "box").exists()

    def test_existing_name(self, cgroupfs) -> None:
        (cgroupfs / "box").mkdir()

        with pytest.raises(RuntimeError, match="already exists"):
            _create_container_cgroup("box", ApptainerCgroupOptions(cpus=1))

    def test_failed_limit_rolls_back(self, cgroupfs, monkeypatch) -> None:
        real_open = open

        def failing_open(path, *args, **kwargs):
            if str(path).endswith("memory.max"):
                raise OSError(errno.EINVAL, "invalid")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr("builtins.open", failing_open)

        with pytest.raises(RuntimeError, match="memory.max"):
            _create_container_cgroup("box", ApptainerCgroupOptions(memory="1G"))
        assert not (cgroupfs / "box").exists()

    def test_remove_kills_then_removes(self, cgroupfs) -> None:
        leaf = _create_container_cgroup("box", ApptainerCgroupOptions(cpus=1))
        kills: list[str] = []
        real_open = open

        def recording_open(path, mode="r", *args, **kwargs):
            if str(path).endswith("cgroup.kill"):
                kills.append(str(path))
            return real_open(path, mode, *args, **kwargs)

        with patch("builtins.open", recording_open):
            _remove_container_cgroup(leaf)

        assert kills == [str(cgroupfs / "box" / "cgroup.kill")]
        assert not (cgroupfs / "box").exists()

    def test_remove_retries_until_processes_exit(self, cgroupfs, monkeypatch) -> None:
        leaf = _create_container_cgroup("box", ApptainerCgroupOptions(cpus=1))
        busy = [2]

        def rmdir(path):
            if busy[0]:
                busy[0] -= 1
                raise OSError(errno.EBUSY, "busy")
            _cgroupfs_rmdir(path)

        monkeypatch.setattr(container_mod.os, "rmdir", rmdir)
        monkeypatch.setattr(container_mod.time, "sleep", lambda _: None)

        _remove_container_cgroup(leaf)

        assert not (cgroupfs / "box").exists()

    def test_remove_gives_up_after_timeout(self, cgroupfs, monkeypatch) -> None:
        leaf = _create_container_cgroup("box", ApptainerCgroupOptions(cpus=1))

        def rmdir(path):
            raise OSError(errno.EBUSY, "busy")

        monkeypatch.setattr(container_mod.os, "rmdir", rmdir)

        _remove_container_cgroup(leaf, timeout=0)

        assert (cgroupfs / "box").exists()

    def test_remove_missing_is_noop(self, cgroupfs) -> None:
        _remove_container_cgroup(str(cgroupfs / "gone" / "init.scope"))


class TestWrapInCgroup:
    def test_moves_launcher_then_runs_command(self, tmp_path) -> None:
        leaf = tmp_path / "init.scope"
        leaf.mkdir()

        result = subprocess.run(
            _wrap_in_cgroup(["sh", "-c", 'echo "$0 $1"', "a b", "c"], str(leaf)),
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0
        assert result.stdout == "a b c\n"
        assert (leaf / "cgroup.procs").read_text().strip().isdigit()

    def test_fails_when_cgroup_is_missing(self, tmp_path) -> None:
        result = subprocess.run(
            _wrap_in_cgroup(["true"], str(tmp_path / "missing")),
            capture_output=True,
            text=True,
        )

        assert result.returncode == 125
        assert "cannot enter cgroup" in result.stderr


class TestWorkerLifecycle:
    def test_start_runs_instance_in_its_cgroup(self) -> None:
        start = endpoint_method(_ContainerActor, "start_instance")
        cgroup = ApptainerCgroupOptions(memory="1G")
        with (
            patch(
                "agentbox.actors.container._create_container_cgroup",
                return_value="/cg/box/init.scope",
            ) as create,
            patch("subprocess.run") as run,
        ):
            leaf = start(None, "i.sif", "inst", [], {}, [], None, None, cgroup, "box")

        assert leaf == "/cg/box/init.scope"
        create.assert_called_once_with("box", cgroup)
        cmd = run.call_args.args[0]
        assert cmd[:2] == ["sh", "-c"]
        assert cmd[3:5] == ["agentbox-cgroup", "/cg/box/init.scope"]
        assert cmd[5:8] == ["apptainer", "instance", "start"]

    def test_failed_start_removes_cgroup(self) -> None:
        start = endpoint_method(_ContainerActor, "start_instance")
        with (
            patch(
                "agentbox.actors.container._create_container_cgroup",
                return_value="/cg/box/init.scope",
            ),
            patch("agentbox.actors.container._remove_container_cgroup") as remove,
            patch(
                "subprocess.run",
                side_effect=subprocess.CalledProcessError(1, "apptainer", "", "boom"),
            ),
        ):
            with pytest.raises(RuntimeError, match="boom"):
                start(
                    None,
                    "i.sif",
                    "inst",
                    [],
                    {},
                    [],
                    None,
                    None,
                    ApptainerCgroupOptions(cpus=1),
                    "box",
                )

        remove.assert_called_once_with("/cg/box/init.scope")

    def test_start_without_cgroup_returns_none(self) -> None:
        start = endpoint_method(_ContainerActor, "start_instance")
        with (
            patch("agentbox.actors.container._create_container_cgroup") as create,
            patch("subprocess.run") as run,
        ):
            assert start(None, "i.sif", "inst", [], {}, []) is None

        create.assert_not_called()
        assert run.call_args.args[0][0] == "apptainer"

    def test_cgroup_requires_name(self) -> None:
        start = endpoint_method(_ContainerActor, "start_instance")

        with pytest.raises(ValueError, match="cgroup_name"):
            start(
                None,
                "i.sif",
                "inst",
                [],
                {},
                [],
                None,
                None,
                ApptainerCgroupOptions(cpus=1),
            )

    @pytest.mark.parametrize("listed_after_stop", [False, True])
    def test_stop_removes_cgroup_only_once_instance_is_gone(
        self, listed_after_stop: bool
    ) -> None:
        stop = endpoint_method(_ContainerActor, "stop_instance")
        absent = subprocess.CompletedProcess([], 0, '{"instances": []}')
        present = subprocess.CompletedProcess(
            [], 0, '{"instances": [{"instance": "inst"}]}'
        )
        clock = [0.0]

        def advance(seconds: float) -> None:
            clock[0] += seconds + 1.0

        with (
            patch(
                "subprocess.run",
                side_effect=[subprocess.CompletedProcess([], 0)]
                + [present if listed_after_stop else absent] * 200,
            ),
            patch(
                "agentbox.actors.container.time.monotonic",
                side_effect=lambda: clock[0],
            ),
            patch("agentbox.actors.container.time.sleep", side_effect=advance),
            patch("agentbox.actors.container._remove_container_cgroup") as remove,
        ):
            if listed_after_stop:
                with pytest.raises(RuntimeError, match="timed out"):
                    stop(None, "inst", None, "/cg/box/init.scope")
            else:
                stop(None, "inst", None, "/cg/box/init.scope")

        if listed_after_stop:
            remove.assert_not_called()
        else:
            remove.assert_called_once_with("/cg/box/init.scope")


class TestContainerClient:
    @pytest.fixture(params=["sync", "async"])
    def started(self, request):
        machine = MagicMock()
        actor = MagicMock()
        machine.proc_mesh.spawn.return_value = actor
        cgroup = ApptainerCgroupOptions(memory="1G", cpus=1)
        c = Container(
            machine,
            image="t.sif",
            instance_name="inst",
            options=ApptainerOptions(cgroup=cgroup),
        )
        leaf = "/cg/box/init.scope"
        if request.param == "async":
            actor.create_staging_dir.choose = AsyncMock(side_effect=["/s", "/h"])
            actor.start_instance.choose = AsyncMock(return_value=leaf)
            actor.stop_instance.choose = AsyncMock()
            actor.cleanup_staging_dir.choose = AsyncMock()
            actor.stop = AsyncMock()
        else:
            actor.create_staging_dir.choose.return_value.get.side_effect = ["/s", "/h"]
            actor.start_instance.choose.return_value.get.return_value = leaf
        return request.param, c, actor, cgroup, leaf

    async def test_lifecycle_places_every_command_in_the_cgroup(self, started):
        mode, c, actor, cgroup, leaf = started
        if mode == "async":
            await c.astart()
        else:
            c.start()

        start_args = actor.start_instance.choose.call_args.args
        assert start_args[-2] == cgroup
        assert start_args[-1] == c._cgroup_name
        assert c._cgroup_name.startswith("agentbox-inst-")

        argv, _ = c._host_argv(["true"], None, None)
        assert argv[:2] == ["sh", "-c"]
        assert argv[3:5] == ["agentbox-cgroup", leaf]
        assert argv[5:7] == ["apptainer", "exec"]

        if mode == "async":
            await c.astop()
        else:
            c.stop()

        assert actor.stop_instance.choose.call_args.args == ("inst", None, leaf)
        assert c._cgroup_path is None
        assert c._host_argv(["true"], None, None)[0][0] == "apptainer"
