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


"""A container pool provisioner for RL task sandboxes.

:class:`TaskProvisioner` runs inside an AgentBox container pool's service
(``agentbox.applications.container_pool``) and turns a task's
:class:`~agentbox.applications.container_pool.ContainerSpec` (its Docker image
name and declared resources) into a sandbox:

* the task's prebuilt SIF for the host's architecture
  (:func:`rl.common.images.sif_path`) and the workdir recorded next to it;
* a per-box writable overlay on node-local disk;
* a cgroup capped at the task's declared CPUs and ``memory_factor`` x memory
  (needs a delegated cgroup root: ``SLURM_CGROUP_DELEGATE=1``);
* a private network whose only way out is a forward proxy on the host
  (:class:`agentbox.applications.private_network.PrivateNetwork`, one per host).

Start a service with it, for example::

    python -m agentbox.applications.container_pool serve ... \\
        --provision-hooks rl.common.task_provisioner:TaskProvisioner \\
        --provision-hooks-kwargs '{"sif_dir": "/shared/sif"}'
"""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
import uuid

from agentbox import ApptainerOptions, Container, Machine
from agentbox.applications.container_pool import (
    ContainerPlan,
    ContainerSpec,
    ProvisionHooks,
)
from agentbox.applications.private_network import PrivateNetwork
from rl.common.images import cgroup_options, read_sidecar, sif_path

logger = logging.getLogger(__name__)


class TaskProvisioner(ProvisionHooks):
    """Prebuilt SIFs, overlays, cgroup caps and private networks; see the module.

    Args:
        sif_dir: Root of the SIFs built by ``build_images``; ``None`` pulls
            ``docker://<image>`` on the host.
        require_sif: Fail instead of pulling when a task's SIF is missing.
        overlay_root: Node-local directory for per-box writable overlays.
        memory_factor: Cgroup memory cap as a multiple of the declared memory.
        cgroup: Cap each box at its task's resources.
        private_network: Give each box its own network namespace.
        fakeroot: Run boxes with ``--fakeroot``.
    """

    def __init__(
        self,
        *,
        sif_dir: str | None = None,
        require_sif: bool = True,
        overlay_root: str = "/tmp/agentbox-overlays",
        memory_factor: float = 1.5,
        cgroup: bool = True,
        private_network: bool = True,
        fakeroot: bool = True,
    ) -> None:
        if require_sif and not sif_dir:
            raise ValueError("require_sif needs sif_dir")
        self.sif_dir = sif_dir
        self.require_sif = require_sif
        self.overlay_root = overlay_root
        self.memory_factor = memory_factor
        self.cgroup = cgroup
        self.private_network = private_network
        self.fakeroot = fakeroot
        self._arch = ""
        self._overlays = ""
        self._network: PrivateNetwork | None = None

    async def setup_host(self, machine: Machine) -> None:
        self._arch = (await machine.arun(["uname", "-m"], check=True)).stdout.strip()
        if self.cgroup:
            check = 'test -n "$SLURM_CGROUP_DELEGATED_DIR" && test -w "$SLURM_CGROUP_DELEGATED_DIR"'
            if (await machine.arun(["sh", "-c", check])).returncode != 0:
                raise RuntimeError(
                    "no writable delegated cgroup root on this host: start the "
                    "workers with SLURM_CGROUP_DELEGATE=1, or set cgroup=False"
                )
        if self.private_network:
            network = PrivateNetwork(machine)
            await network.__aenter__()
            self._network = network
        # One overlay directory per service and host, removed in teardown_host.
        self._overlays = os.path.join(self.overlay_root, uuid.uuid4().hex[:12])
        try:
            await machine.arun(["mkdir", "-p", self._overlays], check=True)
        except BaseException:
            # The service doesn't tear down a host whose setup failed.
            if self._network is not None:
                await self._network.__aexit__(None, None, None)
                self._network = None
            raise

    async def prepare(self, machine: Machine, spec: ContainerSpec) -> ContainerPlan:
        image, workdir = await asyncio.to_thread(self._resolve, spec.image)
        overlay = os.path.join(self._overlays, uuid.uuid4().hex[:12])
        options = ApptainerOptions(
            fakeroot=self.fakeroot,
            overlay=[overlay],
            cgroup=(
                cgroup_options(spec.cpus, spec.memory_gb, self.memory_factor)
                if self.cgroup
                else None
            ),
        )
        env = dict(spec.env)
        if self._network is not None:
            options = self._network.container_options(options)
            env = self._network.container_env(env)
        # Last, so a failure above leaves nothing behind (cleanup only runs
        # after a successful prepare).
        await machine.arun(["mkdir", "-p", overlay], check=True)
        return ContainerPlan(
            image=image,
            options=options,
            env=env,
            workdir=spec.workdir or workdir or "/",
            info={"image_path": image},
            state={"overlay": overlay},
        )

    def _resolve(self, image: str) -> tuple[str, str | None]:
        """Return the image to start and the workdir recorded for it, if any."""
        if self.sif_dir:
            sif = sif_path(self.sif_dir, self._arch, image)
            if sif.exists():
                return str(sif), read_sidecar(sif).get("workdir")
            if self.require_sif:
                raise FileNotFoundError(f"no prebuilt SIF for {image}: {sif}")
            logger.warning("no prebuilt SIF at %s; pulling docker://", sif)
        return f"docker://{image.removeprefix('docker://')}", None

    async def started(
        self, machine: Machine, container: Container, plan: ContainerPlan
    ) -> None:
        plan.state["container"] = container
        if self._network is not None:
            await self._network.aattach(container)

    async def cleanup(self, machine: Machine, plan: ContainerPlan) -> None:
        container = plan.state.get("container")
        if self._network is not None and container is not None:
            try:
                await self._network.adetach(container)
            except Exception:
                logger.warning("detaching the private network failed", exc_info=True)
        overlay = plan.state.get("overlay")
        if overlay:
            await remove_tree(machine, overlay)

    async def teardown_host(self, machine: Machine) -> None:
        network, self._network = self._network, None
        if network is not None:
            await network.__aexit__(None, None, None)
        if self._overlays:
            await remove_tree(machine, self._overlays)


async def remove_tree(machine: Machine, path: str) -> None:
    """Delete a directory on the host, including files of the box's subuids.

    Files a box created as non-root users belong to the host user's subuid
    range, which plain ``rm`` can't remove; retry inside a user namespace that
    maps that range.
    """
    quoted = shlex.quote(path)
    script = (
        f"rm -rf {quoted} 2>/dev/null || "
        f"unshare --map-root-user --map-auto rm -rf {quoted} 2>/dev/null || true"
    )
    try:
        await machine.arun(["sh", "-c", script])
    except Exception:
        logger.warning("removing %s failed", path, exc_info=True)
