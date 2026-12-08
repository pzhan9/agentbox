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

"""TitanRL TerminalBench recipes that sandbox every rollout in AgentBox.

Each recipe starts from TitanRL's own TerminalBench recipe
(``torchtitan_recipes.rl.verifiers_terminal_bench``) and swaps:

1. the agent's runtime: ``vf.DockerConfig()`` becomes
   :class:`rl.common.verifiers_runtime.AgentBoxRuntimeConfig`, which leases a
   container per rollout from an AgentBox container pool;
2. the rollout worker: :class:`rl.titan_rl.worker.AgentBoxVerifiersRolloutWorker`,
   which connects to the service and serves the model endpoint on a routable
   port;
3. in colocated mode only, the actor system:
   :class:`rl.titan_rl.actor_system.ColocatedActorSystem` starts the service on
   the generator hosts. In standalone mode the service runs as its own job
   (``rl/common/agentbox_service.sbatch``) and the actor system stays TitanRL's.

Usage (from the agentbox repo root, so ``rl.titan_rl`` imports)::

    PYTHONPATH=. python -m torchtitan.rl.train \\
        --module rl.titan_rl.recipes --config agentbox_smoke_colocated
    PYTHONPATH=. python -m torchtitan.rl.actors.monarch.launcher.submit \\
        --module rl.titan_rl.recipes --config agentbox_smoke_standalone_slurm

Environment variables (recipes are zero-argument functions):

* ``AGENTBOX_CONTAINER_POOL_FILE``: service file of the standalone service (its URL
  and token; standalone recipes); rollout workers wait for the service to
  come up.
* ``AGENTBOX_SIF_DIR``: root of the SIFs built by ``build_images.py``
  (colocated recipes; the standalone service gets it through
  ``--provision-hooks-kwargs``).
* ``AGENTBOX_TRAIN_DATASET`` / ``AGENTBOX_VALIDATION_DATASET``: Harbor dataset
  ids, defaulting to ``local/tmax@v1`` and ``local/terminal-bench-2-0``.
* ``AGENTBOX_HF_ASSETS``: smoke recipes' Qwen3.5-0.8B weights, defaulting to
  ``./assets/hf/Qwen3.5-0.8B``.
* ``AGENTBOX_CGROUP``: ``0`` turns per-box cgroup caps off in colocated
  recipes (e.g. a single host without cgroup delegation).

Colocated Slurm recipes set ``SLURM_CGROUP_DELEGATE=1`` in the launcher's env,
which TitanRL's ``SlurmLauncher`` exports to every host; that gives Monarch's
worker step the delegated cgroup that per-box caps need.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan.rl.actors.monarch.launcher.base import MonarchControllerWithLauncher
    from torchtitan.rl.controller.controller import Controller

Mode = Literal["standalone", "colocated"]

DEFAULT_TRAIN_DATASET = "local/tmax@v1"
DEFAULT_VALIDATION_DATASET = "local/terminal-bench-2-0"


def _with_agentbox(
    config: Controller.Config,
    *,
    mode: Mode,
    max_containers_per_host: int = 64,
) -> Controller.Config:
    """Return *config* with AgentBox as runtime and rollout worker (and actor system)."""
    from rl.common.verifiers_runtime import AgentBoxRuntimeConfig
    from rl.titan_rl.worker import AgentBoxVerifiersRolloutWorker
    from torchtitan.rl.actors.monarch.system import MonarchActorSystem

    worker = config.rollouter.worker
    environment = worker.environment
    agent = environment.agent.model_copy(update={"runtime": AgentBoxRuntimeConfig()})
    environment = environment.model_copy(update={"agent": agent})
    base_fields = {
        f.name: getattr(worker, f.name)
        for f in dataclasses.fields(worker)
        if f.init and f.name != "environment"
    }
    service_file = None
    if mode == "standalone":
        service_file = os.environ.get("AGENTBOX_CONTAINER_POOL_FILE")
        if not service_file:
            raise ValueError(
                "standalone recipes need AGENTBOX_CONTAINER_POOL_FILE (the service file "
                "written by python -m agentbox.applications.container_pool serve)"
            )
    config.rollouter.worker = AgentBoxVerifiersRolloutWorker.Config(
        **base_fields, environment=environment, service_file=service_file
    )
    if mode == "colocated":
        from rl.titan_rl.actor_system import ColocatedActorSystem

        base = config.actor_system
        base_fields = (
            {f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
            if isinstance(base, MonarchActorSystem.Config)
            else {}
        )
        config.actor_system = ColocatedActorSystem.Config(
            **base_fields,
            sif_dir=os.environ.get("AGENTBOX_SIF_DIR", ""),
            max_containers_per_host=max_containers_per_host,
            cgroup=os.environ.get("AGENTBOX_CGROUP", "1") != "0",
        )
    return config


def _smoke(mode: Mode) -> Controller.Config:
    """Qwen3.5-0.8B on one 4-GPU node: 2-GPU trainer, two 1-GPU generators."""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.models.common.config_utils import decoder_vocab_size
    from torchtitan.models.qwen3_5 import build_model_config
    from torchtitan.rl.controller.controller import AsyncLoopConfig, ValidationConfig
    from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
    from torchtitan_recipes.rl.model_configs import build_rl_model_configs
    from torchtitan_recipes.rl.verifiers_terminal_bench import (
        _terminal_bench_rollouter_config,
        rl_grpo_qwen35_9b_terminal_bench,
    )

    max_context_length = 32768
    config = rl_grpo_qwen35_9b_terminal_bench()
    trainer_parallelism = ParallelismConfig(
        data_parallel_replicate_degree=1,
        data_parallel_shard_degree=2,
        tensor_parallel_degree=1,
    )
    generator_parallelism = InferenceParallelismConfig(
        data_parallel_degree=1, tensor_parallel_degree=1
    )
    trainer_model, generator_model = build_rl_model_configs(
        build_model_config,
        "0.8B",
        seq_len=max_context_length,
        attn_backend="varlen",
        trainer_parallelism=trainer_parallelism,
        generator_parallelism=generator_parallelism,
    )
    config.hf_assets_path = os.environ.get(
        "AGENTBOX_HF_ASSETS", "./assets/hf/Qwen3.5-0.8B"
    )
    config.dump_folder = f"outputs/rl/agentbox_smoke_{mode}"
    config.async_loop = AsyncLoopConfig(
        num_training_steps=10,
        num_prompts_per_train_step=4,
        num_samples_per_prompt=4,
        target_offpolicy_steps=1,
        validation=ValidationConfig(steps=8),
    )
    config.rollouter = _terminal_bench_rollouter_config(
        train_dataset=os.environ.get("AGENTBOX_TRAIN_DATASET", DEFAULT_TRAIN_DATASET),
        validation_dataset=os.environ.get(
            "AGENTBOX_VALIDATION_DATASET", DEFAULT_VALIDATION_DATASET
        ),
        max_context_length=max_context_length,
        max_turns=30,
    )
    config.num_generators = 2
    config.trainer.model = trainer_model
    config.trainer.parallelism = trainer_parallelism
    config.trainer.training.num_tokens_per_microbatch_per_dp_rank = max_context_length
    config.trainer.loss.loss_fn.global_vocab_size = decoder_vocab_size(trainer_model)
    config.trainer.checkpointer.interval = 1000
    config.generator.model = generator_model
    config.generator.parallelism = generator_parallelism
    config.generator.sampling.max_tokens = 4096
    return _with_agentbox(config, mode=mode)


def _slurm(
    config: Controller.Config, *, mode: Mode, gpus_per_node: int = 4
) -> MonarchControllerWithLauncher.Config:
    from torchtitan.rl.actors.monarch.launcher.base import MonarchControllerWithLauncher
    from torchtitan.rl.actors.monarch.launcher.slurm import SlurmLauncher

    env = {"SLURM_CGROUP_DELEGATE": "1"} if mode == "colocated" else {}
    for name in (
        "AGENTBOX_SIF_DIR",
        "AGENTBOX_CGROUP",
        "AGENTBOX_CONTAINER_POOL_FILE",
        "AGENTBOX_HF_ASSETS",
        "AGENTBOX_TRAIN_DATASET",
        "AGENTBOX_VALIDATION_DATASET",
    ):
        if name in os.environ:
            env[name] = os.environ[name]
    return MonarchControllerWithLauncher.Config.from_controller_config(
        config,
        launcher=SlurmLauncher.Config(gpus_per_node=gpus_per_node, env=env),
    )


def agentbox_smoke_standalone() -> Controller.Config:
    """Smoke run (single host) against a standalone AgentBox service."""
    return _smoke("standalone")


def agentbox_smoke_colocated() -> Controller.Config:
    """Smoke run (single host) with AgentBox on the generator host."""
    return _smoke("colocated")


def agentbox_smoke_standalone_slurm() -> MonarchControllerWithLauncher.Config:
    """``agentbox_smoke_standalone`` through TitanRL's Slurm launcher (1 node)."""
    return _slurm(_smoke("standalone"), mode="standalone")


def agentbox_smoke_colocated_slurm() -> MonarchControllerWithLauncher.Config:
    """``agentbox_smoke_colocated`` through TitanRL's Slurm launcher (1 node)."""
    return _slurm(_smoke("colocated"), mode="colocated")


def _qwen35_9b(mode: Mode) -> Controller.Config:
    """TitanRL's 9B TerminalBench recipe with AgentBox sandboxes.

    Up to ~1536 live boxes (12 prompts x 32 samples x 4 in flight). Standalone:
    give the service that many slots (e.g. NUM_WORKERS=24 x BOXES_PER_WORKER=64).
    Colocated: the generator hosts can't hold that many; lower the rollouts in
    flight (``async_loop``) to what their spare CPUs allow. Acquires that wait
    for a slot count against Verifiers' setup timeout.
    """
    from torchtitan_recipes.rl.verifiers_terminal_bench import (
        _terminal_bench_rollouter_config,
        rl_grpo_qwen35_9b_terminal_bench,
    )

    config = rl_grpo_qwen35_9b_terminal_bench()
    config.dump_folder = f"outputs/rl/qwen35_9b_terminal_bench_agentbox_{mode}"
    # Datasets build_images can build (TitanRL's default validates on TB 2.1).
    config.rollouter = _terminal_bench_rollouter_config(
        train_dataset=os.environ.get("AGENTBOX_TRAIN_DATASET", DEFAULT_TRAIN_DATASET),
        validation_dataset=os.environ.get(
            "AGENTBOX_VALIDATION_DATASET", DEFAULT_VALIDATION_DATASET
        ),
        max_context_length=131072,
        max_turns=120,
    )
    return _with_agentbox(config, mode=mode)


def rl_grpo_qwen35_9b_terminal_bench_agentbox_standalone_slurm() -> (
    MonarchControllerWithLauncher.Config
):
    """9B recipe on Slurm (16 GPUs) with a standalone AgentBox service."""
    return _slurm(_qwen35_9b("standalone"), mode="standalone")


def rl_grpo_qwen35_9b_terminal_bench_agentbox_colocated_slurm() -> (
    MonarchControllerWithLauncher.Config
):
    """9B recipe on Slurm (16 GPUs) with AgentBox colocated on generator hosts."""
    return _slurm(_qwen35_9b("colocated"), mode="colocated")
