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


"""Tests for the RL examples' TaskProvisioner (stand-in Machine and network)."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from agentbox import ApptainerOptions
from agentbox.applications.container_pool import ContainerSpec
from rl.common import task_provisioner
from rl.common.images import cgroup_options, image_key, sif_path

IMAGE = "alexgshaw/fix-git:20251031"


@dataclasses.dataclass
class Result:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""


class FakeMachine:
    def __init__(self, arch: str = "aarch64", cgroup_ok: bool = True) -> None:
        self.arch = arch
        self.cgroup_ok = cgroup_ok
        self.commands: list[list[str]] = []

    async def arun(self, cmd: list[str], **kwargs: Any) -> Result:
        self.commands.append(cmd)
        if cmd == ["uname", "-m"]:
            return Result(stdout=f"{self.arch}\n")
        if "SLURM_CGROUP_DELEGATED_DIR" in cmd[-1]:
            return Result(returncode=0 if self.cgroup_ok else 1)
        return Result()


class FakeNetwork:
    instances: list[FakeNetwork] = []

    def __init__(self, machine: Any) -> None:
        self.machine = machine
        self.started = self.closed = False
        self.attached: list[Any] = []
        self.detached: list[Any] = []
        FakeNetwork.instances.append(self)

    async def __aenter__(self) -> FakeNetwork:
        self.started = True
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed = True

    def container_options(self, options: ApptainerOptions) -> ApptainerOptions:
        return dataclasses.replace(options, network="none")

    def container_env(self, env: dict[str, str]) -> dict[str, str]:
        return {**env, "HTTPS_PROXY": "http://127.0.0.1:3128"}

    async def aattach(self, container: Any) -> None:
        self.attached.append(container)

    async def adetach(self, container: Any) -> None:
        self.detached.append(container)


@pytest.fixture(autouse=True)
def fake_network() -> Any:
    FakeNetwork.instances.clear()
    with patch.object(task_provisioner, "PrivateNetwork", FakeNetwork):
        yield


@pytest.fixture
def sifs(tmp_path: Path) -> Path:
    sif = sif_path(tmp_path, "aarch64", IMAGE)
    sif.parent.mkdir(parents=True)
    sif.write_text("sif")
    sif.with_suffix(".json").write_text(json.dumps({"workdir": "/app"}))
    return tmp_path


def test_image_helpers() -> None:
    assert (
        image_key("docker://alexgshaw/fix-git:20251031") == "alexgshaw_fix-git_20251031"
    )
    assert sif_path("/s", "x86_64", "a/b:c") == Path("/s/x86_64/a_b_c.sif")
    options = cgroup_options(1.0, 2.0, 1.5)
    assert (options.memory, options.memory_swap, options.cpus) == (
        "3072M",
        "3072M",
        1.0,
    )
    assert cgroup_options(None, None, 1.5).memory == "3072M"


async def test_box_setup_lifecycle(sifs: Path) -> None:
    provisioner = task_provisioner.TaskProvisioner(sif_dir=str(sifs))
    machine = FakeMachine()
    await provisioner.setup_host(machine)  # type: ignore[arg-type]
    network = FakeNetwork.instances[0]
    assert network.started

    result = await provisioner.prepare(
        machine,  # type: ignore[arg-type]
        ContainerSpec(image=IMAGE, cpus=2.0, memory_gb=4.0),
    )
    assert result.image == str(sif_path(sifs, "aarch64", IMAGE))
    assert result.workdir == "/app" and result.info["image_path"] == result.image
    options = result.options
    assert options is not None and options.fakeroot and options.network == "none"
    assert options.cgroup is not None and options.cgroup.memory == "6144M"
    assert options.cgroup.cpus == 2.0
    overlay = result.state["overlay"]
    assert options.overlay == [overlay]
    assert ["mkdir", "-p", overlay] in machine.commands
    assert result.env == {"HTTPS_PROXY": "http://127.0.0.1:3128"}

    box = object()
    await provisioner.started(machine, box, result)  # type: ignore[arg-type]
    assert network.attached == [box]
    await provisioner.cleanup(machine, result)  # type: ignore[arg-type]
    assert network.detached == [box]
    assert any("rm -rf" in cmd[-1] and overlay in cmd[-1] for cmd in machine.commands)
    await provisioner.teardown_host(machine)  # type: ignore[arg-type]
    assert network.closed


async def test_task_workdir_wins_and_missing_sif(sifs: Path) -> None:
    provisioner = task_provisioner.TaskProvisioner(
        sif_dir=str(sifs), private_network=False
    )
    machine = FakeMachine()
    await provisioner.setup_host(machine)  # type: ignore[arg-type]
    result = await provisioner.prepare(
        machine,  # type: ignore[arg-type]
        ContainerSpec(image=IMAGE, workdir="/task"),
    )
    assert result.workdir == "/task" and result.options.network is None  # type: ignore[union-attr]
    with pytest.raises(FileNotFoundError, match="no prebuilt SIF"):
        await provisioner.prepare(machine, ContainerSpec(image="other:1"))  # type: ignore[arg-type]
    lenient = task_provisioner.TaskProvisioner(
        sif_dir=str(sifs), require_sif=False, private_network=False
    )
    await lenient.setup_host(machine)  # type: ignore[arg-type]
    pulled = await lenient.prepare(machine, ContainerSpec(image="other:1"))  # type: ignore[arg-type]
    assert pulled.image == "docker://other:1" and pulled.workdir == "/"


async def test_setup_host_needs_a_delegated_cgroup_root() -> None:
    hooks = task_provisioner.TaskProvisioner(require_sif=False, private_network=False)
    with pytest.raises(RuntimeError, match="SLURM_CGROUP_DELEGATE=1"):
        await hooks.setup_host(FakeMachine(cgroup_ok=False))  # type: ignore[arg-type]
    relaxed = task_provisioner.TaskProvisioner(
        require_sif=False, private_network=False, cgroup=False
    )
    await relaxed.setup_host(FakeMachine(cgroup_ok=False))  # type: ignore[arg-type]
    result = await relaxed.prepare(FakeMachine(), ContainerSpec(image=IMAGE))  # type: ignore[arg-type]
    assert result.options.cgroup is None  # type: ignore[union-attr]


def test_hooks_copy_per_host() -> None:
    provisioner = task_provisioner.TaskProvisioner(sif_dir="/s")
    clone = copy.deepcopy(provisioner)
    assert clone.sif_dir == "/s" and clone is not provisioner
    with pytest.raises(ValueError):
        task_provisioner.TaskProvisioner()
