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


"""Prebuilt task images and cgroup caps for RL sandboxes.

Shared by the service's provisioner and the image builder; deliberately free of
Verifiers imports, so the AgentBox cluster's environment only needs AgentBox.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

from agentbox import ApptainerCgroupOptions

# Memory (GB) for tasks that declare none: what TerminalBench tasks declare.
DEFAULT_TASK_MEMORY_GB = 2.0


def image_key(image: str) -> str:
    """File name stem of a task image's prebuilt SIF.

    ``alexgshaw/fix-git:20251031`` -> ``alexgshaw_fix-git_20251031``.
    """
    return re.sub(r"[^A-Za-z0-9._-]", "_", image.removeprefix("docker://"))


def sif_path(sif_dir: str | os.PathLike[str], arch: str, image: str) -> Path:
    """Where ``build_images`` puts the SIF of *image* for *arch* (``uname -m``)."""
    return Path(sif_dir) / arch / f"{image_key(image)}.sif"


def read_sidecar(sif: Path) -> dict[str, Any]:
    """Metadata written next to a SIF by ``build_images`` (e.g. its ``workdir``)."""
    meta = sif.with_suffix(".json")
    return json.loads(meta.read_text()) if meta.exists() else {}


def cgroup_options(
    cpu: float | None, memory_gb: float | None, memory_factor: float
) -> ApptainerCgroupOptions:
    """Cgroup limits for a task: its declared CPUs and ``memory_factor`` x memory."""
    mib = math.ceil((memory_gb or DEFAULT_TASK_MEMORY_GB) * memory_factor * 1024)
    return ApptainerCgroupOptions(memory=f"{mib}M", memory_swap=f"{mib}M", cpus=cpu)
