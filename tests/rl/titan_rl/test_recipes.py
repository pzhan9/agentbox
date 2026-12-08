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

"""Build every TitanRL AgentBox recipe (needs torchtitan, its recipes, verifiers)."""

from __future__ import annotations

import pytest

pytest.importorskip("verifiers")
pytest.importorskip("torchtitan.rl")
pytest.importorskip("torchtitan_recipes.rl.verifiers_terminal_bench")

from rl.titan_rl import recipes  # noqa: E402

LOCAL = ["agentbox_smoke_standalone", "agentbox_smoke_colocated"]
SLURM = [
    "agentbox_smoke_standalone_slurm",
    "agentbox_smoke_colocated_slurm",
    "rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm",
    "rl_grpo_qwen35_9b_terminal_bench_agentbox_colocated_slurm",
]


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTBOX_SIF_DIR", "/sif")
    monkeypatch.setenv("AGENTBOX_CONTAINER_POOL_FILE", "/tmp/run.service.json")


@pytest.mark.parametrize("name", LOCAL + SLURM)
def test_recipe_uses_agentbox(name: str) -> None:
    from rl.common.verifiers_runtime import AgentBoxRuntimeConfig
    from rl.titan_rl.actor_system import ColocatedActorSystem
    from rl.titan_rl.worker import AgentBoxVerifiersRolloutWorker
    from torchtitan.rl.actors.monarch.system import MonarchActorSystem

    config = getattr(recipes, name)()
    worker = config.rollouter.worker
    assert isinstance(worker, AgentBoxVerifiersRolloutWorker.Config)
    assert isinstance(worker.environment.agent.runtime, AgentBoxRuntimeConfig)
    if "standalone" in name:
        assert worker.service_file == "/tmp/run.service.json"
        assert type(config.actor_system) is MonarchActorSystem.Config
    else:
        assert worker.service_file is None
        assert type(config.actor_system) is ColocatedActorSystem.Config
        assert config.actor_system.sif_dir == "/sif"
    if name in SLURM:
        env = config.launcher.env
        assert ("SLURM_CGROUP_DELEGATE" in env) == ("colocated" in name)
        assert env["AGENTBOX_SIF_DIR"] == "/sif"
        assert env["AGENTBOX_CONTAINER_POOL_FILE"] == "/tmp/run.service.json"


def test_standalone_needs_a_service_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTBOX_CONTAINER_POOL_FILE")
    with pytest.raises(ValueError, match="AGENTBOX_CONTAINER_POOL_FILE"):
        recipes.agentbox_smoke_standalone()


def test_colocated_cgroup_caps_can_be_turned_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert recipes.agentbox_smoke_colocated().actor_system.cgroup is True
    monkeypatch.setenv("AGENTBOX_CGROUP", "0")
    assert recipes.agentbox_smoke_colocated().actor_system.cgroup is False
