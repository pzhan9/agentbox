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

"""Machine-like wrapper for Apptainer containers.

Provides :class:`Container` for executing commands inside an Apptainer
instance via ``apptainer exec`` from the host side, using a
:class:`~agentbox.actors.machine.Machine` for remote execution.  Monarch
runs on the host — the container image does not need Monarch installed.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import os
import re
import shlex
import tempfile
import time
import uuid
import warnings
from typing import Literal, TYPE_CHECKING

from agentbox.actors.machine import Machine
from agentbox.actors.target import ExecutionTarget
from agentbox.remote import tree_archive
from agentbox.remote.file_transfer import FileCopyError
from monarch.actor import Actor, endpoint, ProcMesh


if TYPE_CHECKING:
    from agentbox.remote.subprocess import CompletedProcess
    from agentbox.tasks.api import TaskPool
    from monarch._src.actor.actor_mesh import ActorMesh


logger = logging.getLogger(__name__)

# Moves a staged upload ($1) to its destination ($2), creating parent dirs.
_PLACE = 'mkdir -p "$(dirname "$2")" && mv -f "$1" "$2"'

# Unpacks a staged directory archive ($1) into $2, then removes the archive.
_UNPACK = 'mkdir -p "$2" && tar -xf "$1" -C "$2"; status=$?; rm -f "$1"; exit $status'

# Exit status of _STAGE after archiving a directory. An exit status, unlike a
# marker on stdout, cannot be disturbed by what Apptainer or a wrapper prints.
_STAGED_DIRECTORY = 10

# Stages $1 at $2 for download: a file is copied; a directory is archived and
# the step exits with _STAGED_DIRECTORY.
_STAGE = (
    'if [ -d "$1" ]; then tar -cf "$2" -C "$1" . || exit; '
    f"exit {_STAGED_DIRECTORY}; "
    'else cp "$1" "$2"; fi'
)

# Defines rename SRC DST: a plain rename, even when DST is a symlink to a
# directory (plain mv would move SRC into that directory). GNU mv spells this
# -T and BSD/macOS mv -h.
_RENAME = (
    "if mv --version >/dev/null 2>&1; then nofollow=-T; else nofollow=-h; fi; "
    'rename() { mv -f "$nofollow" -- "$1" "$2"; }; '
)

# Host side of an upload: moves the received file $1 into the staging directory
# as $2, then runs the in-container step given as the remaining arguments.
_HOST_GIVE = _RENAME + 'rename "$1" "$2" && shift 2 && exec "$@"'

# Host side of a download: runs the in-container step given after $1 and $2,
# then moves the staged $1 out of the container's reach to $2 and checks that
# it is still a regular file before the host reads it. Exits with the step's
# status (0 or _STAGED_DIRECTORY) on success.
_HOST_TAKE = _RENAME + (
    'src=$1 dst=$2; shift 2; "$@"; status=$?; '
    f"case $status in 0|{_STAGED_DIRECTORY}) ;; *) exit $status;; esac; "
    'rename "$src" "$dst" || exit; '
    'if [ -L "$dst" ] || [ ! -f "$dst" ]; then '
    'echo "staged copy is not a regular file" >&2; exit 1; fi; '
    'exit "$status"'
)


def _subprocess_output_text(stderr: str | bytes | None) -> str:
    """Return captured subprocess stderr as text for diagnostics."""
    if isinstance(stderr, bytes):
        return stderr.decode(errors="replace")
    return stderr if stderr is not None else "(no stderr)"


class ApptainerNotFoundError(RuntimeError):
    """Raised when the ``apptainer`` binary is not found on the target node."""


@dataclasses.dataclass
class BindMount:
    """A bind-mount specification for Apptainer (``--bind src[:dst[:opts]]``).

    Args:
        src: Source path on the **remote compute node** to mount into the
            container.
        dst: Destination path inside the container.  Defaults to ``src``
            (same-path mount) when ``None``.
        options: Mount access mode: ``"ro"`` for read-only or ``"rw"`` for
            read-write (Apptainer default when omitted).
    """

    src: str
    dst: str | None = None
    options: Literal["ro", "rw"] | None = None

    def to_arg(self) -> str:
        """Render to an Apptainer ``--bind`` argument string."""
        if self.options is not None:
            dst = self.dst if self.dst is not None else self.src
            return f"{self.src}:{dst}:{self.options}"
        if self.dst is not None:
            return f"{self.src}:{self.dst}"
        return self.src


def _normalize_bind(mount: str | BindMount) -> str:
    """Normalize a bind-mount spec to a raw ``--bind`` argument string."""
    if isinstance(mount, BindMount):
        return mount.to_arg()
    return mount


def _bind_dst(bind: str) -> str:
    """Return the container-side destination path of a ``--bind`` spec.

    Apptainer bind syntax is ``src[:dst[:opts]]``; the destination defaults to
    the source when no ``dst`` is given.  Used to detect whether a destination
    path is already bound (exact match — not a substring, which would let
    ``/workspace`` falsely satisfy a request for ``/work``).
    """
    parts = bind.split(":")
    return parts[1] if len(parts) >= 2 else parts[0]


def _format_apptainer_command_for_log(cmd: list[str]) -> str:
    """Shell-format an Apptainer command without exposing ``--env`` values."""
    redacted: list[str] = []
    redact_next = False
    for arg in cmd:
        if redact_next:
            key, separator, _ = arg.partition("=")
            redacted.append(f"{key}=<redacted>" if separator else "<redacted>")
            redact_next = False
        elif arg == "--env":
            redacted.append(arg)
            redact_next = True
        elif arg.startswith("--env="):
            key, separator, _ = arg[len("--env=") :].partition("=")
            redacted.append(
                f"--env={key}=<redacted>" if separator else "--env=<redacted>"
            )
        else:
            redacted.append(arg)
    return shlex.join(redacted)


_CGROUP_ROOT = "/sys/fs/cgroup"
_CGROUP_CPU_PERIOD_US = 100_000
# Seconds to wait for processes to exit after ``cgroup.kill`` before giving up
# on removing a container's cgroup.
_CGROUP_REMOVE_TIMEOUT = 5.0
_CGROUP_SIZE_RE = re.compile(
    r"^\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>[kmgtpe]?)(?:i?b)?\s*$",
    re.IGNORECASE,
)
_CGROUP_SIZE_POWERS = {"": 0, "k": 1, "m": 2, "g": 3, "t": 4, "p": 5, "e": 6}


def _parse_cgroup_size(value: str, *, option: str) -> int:
    """Parse an Apptainer-style size (``512M``, ``2GiB``, bytes) to a byte count."""
    match = _CGROUP_SIZE_RE.fullmatch(value)
    if match is None:
        raise ValueError(
            f"{option} must be a byte count or binary size such as '512M': {value!r}"
        )
    power = _CGROUP_SIZE_POWERS[match.group("unit").lower()]
    size = float(match.group("value")) * 1024**power
    if size < 1 or size != int(size):
        raise ValueError(f"{option} must resolve to a positive whole byte count")
    return int(size)


@dataclasses.dataclass(frozen=True)
class ApptainerCgroupOptions:
    """Per-container cgroup v2 limits under a scheduler-delegated cgroup root.

    AgentBox creates one cgroup per container beneath the worker's delegated
    cgroup root, writes the limits to it directly, and moves the instance and
    every command run in it there. No systemd and no root are needed, but the
    worker must run in a writable delegated root: on Slurm, launch the worker
    step with ``SLURM_CGROUP_DELEGATE=1`` (the cgroup delegation SPANK plugin
    then exports ``SLURM_CGROUP_DELEGATED_DIR``). AgentBox's Slurm resource
    manager does this for its workers. The root must offer every controller
    the limits need: ``cpu`` for ``cpus``, ``memory`` for the memory limits.

    Args:
        memory: Memory limit as a byte count or binary size (``"3G"``,
            ``"512MiB"``). Written to ``memory.max``; the kernel OOM-kills
            processes in the container when it is exceeded.
        memory_swap: Memory plus swap limit, following the Docker convention
            (``"-1"`` for unlimited swap). Requires ``memory``. Set it equal to
            ``memory`` to forbid swap.
        cpus: CPU limit in cores, possibly fractional. Written to ``cpu.max``.
    """

    memory: str | None = None
    memory_swap: str | None = None
    cpus: float | None = None

    def __post_init__(self) -> None:
        memory = (
            None
            if self.memory is None
            else _parse_cgroup_size(self.memory, option="memory")
        )
        if self.memory_swap is not None and self.memory_swap.strip() != "-1":
            if memory is None:
                raise ValueError("memory_swap requires memory")
            swap = _parse_cgroup_size(self.memory_swap, option="memory_swap")
            if swap < memory:
                raise ValueError("memory_swap cannot be smaller than memory")
        elif self.memory_swap is not None and memory is None:
            raise ValueError("memory_swap requires memory")
        if self.cpus is not None and (
            isinstance(self.cpus, bool)
            or not math.isfinite(float(self.cpus))
            or self.cpus <= 0
        ):
            raise ValueError("cpus must be a finite number greater than zero")

    def required_controllers(self) -> tuple[str, ...]:
        """Controllers the delegated root must enable for these limits."""
        required: list[str] = []
        if self.cpus is not None:
            required.append("cpu")
        if self.memory is not None:
            required.append("memory")
        return tuple(required)

    def limit_files(self) -> dict[str, str]:
        """Map cgroup v2 interface files to the values to write."""
        files: dict[str, str] = {}
        if self.cpus is not None:
            quota = max(1, math.ceil(float(self.cpus) * _CGROUP_CPU_PERIOD_US))
            files["cpu.max"] = f"{quota} {_CGROUP_CPU_PERIOD_US}"
        if self.memory is not None:
            memory = _parse_cgroup_size(self.memory, option="memory")
            files["memory.max"] = str(memory)
            if self.memory_swap is not None:
                if self.memory_swap.strip() == "-1":
                    files["memory.swap.max"] = "max"
                else:
                    total = _parse_cgroup_size(self.memory_swap, option="memory_swap")
                    # The Docker convention counts memory+swap; cgroup v2
                    # stores swap alone.
                    files["memory.swap.max"] = str(total - memory)
        return files


@dataclasses.dataclass
class ApptainerOptions:
    """Named options for Apptainer container execution.

    Covers the most commonly used flags.  For anything not listed here,
    use ``extra_args`` to pass raw arguments to ``apptainer``.

    Args:
        nv: Pass ``--nv`` for NVIDIA GPU access (via NVML).
        userns: Pass ``--userns`` to run in a new user namespace.
        nvccli: Pass ``--nvccli`` for NVIDIA Container CLI GPU access.
        rocm: Pass ``--rocm`` for AMD ROCm GPU access.
        writable_tmpfs: Pass ``--writable-tmpfs`` to overlay a writable tmpfs
            on the read-only SIF image (required for ``pip install`` etc.).
        no_home: Pass ``--no-home`` to prevent the host home directory from
            being mounted inside the container.  Enabled by default.
        contain: Pass ``--contain`` for a minimal ``/dev`` and empty home/tmp.
        containall: Pass ``--containall`` for ``--contain`` plus PID and IPC
            namespace isolation.  Enabled by default and supersedes ``contain``
            when both are set.  Setting this to ``False`` shares the worker's
            PID and IPC namespaces and emits a security warning.
        fakeroot: Pass ``--fakeroot`` to run as a fake root user inside the
            container.
        network: Create a network namespace at instance startup with
            ``--net --network <name>``. Use ``"none"`` for a loopback-only
            namespace suitable for untrusted workloads.
        overlay: Persistent overlay paths passed as ``--overlay <path>`` to
            both ``instance start`` and every ``exec``.  Each entry may be a
            plain path (``/tmp/overlay.img``) or a colon-suffixed read-only
            mount (``/tmp/overlay.img:ro``).
        writable: Pass ``--writable`` to modify an overlay embedded in the SIF.
            Mutually exclusive with ``writable_tmpfs``; when both are set
            ``writable`` takes precedence.
        cgroup: Per-container memory and CPU limits under a scheduler-delegated
            cgroup root; see :class:`ApptainerCgroupOptions`. Applied by
            AgentBox on the worker, not passed to Apptainer as flags.
        extra_args: Raw extra arguments appended after all named flags.
    """

    # GPU passthrough
    nv: bool = False
    nvccli: bool = False
    rocm: bool = False

    # User namespace isolation
    userns: bool = False

    # Filesystem / environment isolation
    writable_tmpfs: bool = False
    no_home: bool = True
    contain: bool = False
    containall: bool = True

    # Privilege
    fakeroot: bool = False

    # Network namespaces are instance state, so render this only for startup.
    network: str | None = None

    # Persistent overlays: each entry is an overlay path or ``path:ro`` string.
    # Passed as one ``--overlay <path>`` flag per entry to ``instance start``
    # only — the overlay is already mounted as part of the running instance and
    # must NOT be re-passed to ``apptainer exec instance://``.
    overlay: list[str] = dataclasses.field(default_factory=list)

    # Modify an overlay that is embedded in the SIF (``--writable``).
    # Mutually exclusive with ``writable_tmpfs``; ``writable`` takes precedence
    # when both are set (Apptainer ignores ``--writable-tmpfs`` with ``--writable``).
    # Like ``overlay``, only passed to ``instance start``, not to ``exec``.
    writable: bool = False

    # Per-container cgroup limits, managed by AgentBox on the worker.
    cgroup: ApptainerCgroupOptions | None = None

    # Escape hatch
    extra_args: list[str] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.containall:
            warnings.warn(
                "ApptainerOptions(containall=False) shares the worker's PID and IPC "
                "namespaces. Without separate filesystem containment, host-backed "
                "paths such as /tmp may also be visible. This is unsafe for untrusted "
                "workloads; use containall=True unless host namespace sharing is "
                "explicitly required.",
                UserWarning,
                stacklevel=2,
            )

    def _common_args(self) -> list[str]:
        """Flags valid for both ``instance start`` and ``exec instance://``."""
        args: list[str] = []
        if self.userns:
            args.append("--userns")
        if self.nv:
            args.append("--nv")
        if self.nvccli:
            args.append("--nvccli")
        if self.rocm:
            args.append("--rocm")
        if self.no_home:
            args.append("--no-home")
        if self.containall:
            args.append("--containall")
        elif self.contain:
            args.append("--contain")
        args.extend(self.extra_args)
        return args

    def to_exec_args(self) -> list[str]:
        """Render flags valid for ``apptainer exec instance://``.

        Excludes instance-scoped filesystem, privilege, and network flags:
        they are established by ``instance start`` and must not be re-passed
        on each ``exec``. ``--fakeroot`` is also silently
        ignored by Apptainer when joining a running instance and produces an
        INFO message on stderr that causes false ``FileCopyError`` failures.
        """
        args = self._common_args()
        if self.writable_tmpfs:
            args.insert(0, "--writable-tmpfs")
        return args

    def to_start_args(self) -> list[str]:
        """Render flags for ``apptainer instance start`` (superset of exec args).

        Includes ``--overlay``, ``--writable``, and ``--fakeroot`` which are
        applied once at instance startup.  ``--writable`` takes precedence over
        ``--writable-tmpfs`` when both are set.
        """
        args = self._common_args()
        if self.network:
            args += ["--net", "--network", self.network]
        if self.fakeroot:
            args.append("--fakeroot")
        if self.writable:
            args.insert(0, "--writable")
        elif self.writable_tmpfs:
            args.insert(0, "--writable-tmpfs")
        for ov in self.overlay:
            args += ["--overlay", ov]
        return args


# Shared Apptainer command builders


def _apptainer_command(*args: str, config_path: str | None = None) -> list[str]:
    """Build an Apptainer command with an optional global config file."""
    cmd = ["apptainer"]
    if config_path is not None:
        cmd += ["--config", config_path]
    cmd.extend(args)
    return cmd


def _build_exec_prefix(
    instance_name: str,
    *,
    apptainer_config_path: str | None = None,
    instance_env: dict[str, str] | None = None,
    apptainer_args: list[str] | None = None,
    bind_mounts: list[str] | None = None,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> list[str]:
    """Build an ``apptainer exec`` command prefix.

    Pure string logic — no RPC, no subprocess calls.  Used by
    :class:`Container`.

    Args:
        instance_name: Apptainer instance name (used as ``instance://<name>``).
        apptainer_config_path: Config file path on the remote worker.
        instance_env: Base environment variables configured on the instance.
        apptainer_args: Extra arguments (e.g. ``["--nv"]``).
        bind_mounts: Bind-mount specs (``"src:dst"`` strings).
        env: Additional per-call environment variables.
        cwd: Working directory inside the container (``--pwd``).
    """
    cmd = _apptainer_command("exec", "--cleanenv", config_path=apptainer_config_path)

    # Merge env layers: instance env first, then per-call env.
    # Do NOT inject a default PATH — let the SIF's %environment handle it.
    # Docker-converted SIFs preserve the Docker ENV PATH, and conda-based
    # images have their PATH set in %environment. Overriding it here would
    # shadow the SIF's own environment (breaking conda images, etc.).
    # Users who need a specific PATH can pass env={"PATH": "..."} to Container.
    merged_env: dict[str, str] = {}
    if instance_env:
        merged_env.update(instance_env)
    if env:
        merged_env.update(env)

    for key, value in merged_env.items():
        cmd += ["--env", f"{key}={value}"]

    if cwd is not None:
        cmd += ["--pwd", cwd]

    if bind_mounts:
        for mount in bind_mounts:
            cmd += ["--bind", mount]

    if apptainer_args:
        cmd += apptainer_args

    cmd.append(f"instance://{instance_name}")
    return cmd


def _build_start_cmd(
    image: str,
    name: str,
    apptainer_args: list[str],
    env: dict[str, str],
    binds: list[str],
    *,
    apptainer_config_path: str | None = None,
) -> list[str]:
    """Build an ``apptainer instance start`` command.

    Pure string logic — no RPC, no subprocess calls.  Mirrors the command
    constructed inside :meth:`_ContainerActor.start_instance` so the client
    can log the equivalent shell command before dispatching the RPC.
    """
    cmd = _apptainer_command(
        "instance", "start", "--cleanenv", config_path=apptainer_config_path
    )

    for mount in binds:
        cmd += ["--bind", mount]

    for key, value in env.items():
        cmd += ["--env", f"{key}={value}"]

    cmd += apptainer_args
    cmd += [image, name]
    return cmd


# Per-container cgroups (worker side). A container's cgroup is
# ``<delegated root>/<name>``, which holds its limits; its processes live in
# the ``init.scope`` leaf beneath it, so the limits apply to all of them while
# the parent stays free to enable controllers for nested use.


def _current_cgroup_dir() -> str | None:
    """Return this process's cgroup v2 directory, or None without cgroup v2."""
    try:
        with open("/proc/self/cgroup") as f:
            membership = f.read()
    except OSError:
        return None
    for line in membership.splitlines():
        if line.startswith("0::"):
            relative = line[3:].strip().lstrip("/")
            return os.path.normpath(os.path.join(_CGROUP_ROOT, relative))
    return None


def _delegated_cgroup_root() -> str:
    """Return the writable cgroup root delegated to this worker.

    Uses ``SLURM_CGROUP_DELEGATED_DIR`` when the Slurm delegation plugin sets
    it, and otherwise the parent of a worker already placed in ``init.scope``
    (the systemd/SPANK delegation layout). Never guesses from an arbitrary
    task cgroup: its parent belongs to the scheduler.
    """
    current = _current_cgroup_dir()
    if current is None:
        raise RuntimeError(
            "cgroup limits need Linux cgroup v2; this worker has no cgroup v2 "
            "membership in /proc/self/cgroup"
        )
    configured = os.environ.get("SLURM_CGROUP_DELEGATED_DIR")
    if configured:
        root = os.path.normpath(configured)
        if not (
            os.path.isabs(root)
            and os.path.commonpath((_CGROUP_ROOT, root)) == _CGROUP_ROOT
            and os.path.commonpath((root, current)) == root
        ):
            raise RuntimeError(
                f"SLURM_CGROUP_DELEGATED_DIR={configured!r} does not contain this "
                f"worker's cgroup {current!r}"
            )
    elif os.path.basename(current) == "init.scope":
        root = os.path.dirname(current)
    else:
        raise RuntimeError(
            "cgroup limits need a scheduler-delegated cgroup root, but this "
            f"worker's cgroup {current!r} is not delegated. On Slurm, launch the "
            "worker step with SLURM_CGROUP_DELEGATE=1."
        )
    if not os.access(root, os.W_OK):
        raise RuntimeError(f"delegated cgroup root {root!r} is not writable")
    return root


def _enable_cgroup_controllers(root: str, required: tuple[str, ...]) -> None:
    """Enable *required* controllers for children of *root*, or raise."""
    if not required:
        return
    with open(os.path.join(root, "cgroup.controllers")) as f:
        available = set(f.read().split())
    missing = [c for c in required if c not in available]
    if missing:
        raise RuntimeError(
            f"cgroup controllers {', '.join(missing)} are not available at {root!r} "
            f"(available: {', '.join(sorted(available)) or 'none'})"
        )
    subtree = os.path.join(root, "cgroup.subtree_control")
    with open(subtree) as f:
        enabled = set(f.read().split())
    for controller in required:
        if controller in enabled:
            continue
        try:
            with open(subtree, "w") as f:
                f.write(f"+{controller}\n")
        except OSError as error:
            raise RuntimeError(
                f"cannot enable cgroup controller {controller!r} at {root!r}: {error}"
            ) from error


def _create_container_cgroup(name: str, cgroup: ApptainerCgroupOptions) -> str:
    """Create the container's cgroup with its limits and return its process leaf."""
    root = _delegated_cgroup_root()
    _enable_cgroup_controllers(root, cgroup.required_controllers())
    path = os.path.join(root, name)
    try:
        os.mkdir(path)
    except FileExistsError:
        raise RuntimeError(f"cgroup {path!r} already exists") from None
    try:
        for filename, value in cgroup.limit_files().items():
            try:
                with open(os.path.join(path, filename), "w") as f:
                    f.write(f"{value}\n")
            except OSError as error:
                raise RuntimeError(
                    f"cannot set cgroup limit {filename}={value!r} at {path!r}: {error}"
                ) from error
        leaf = os.path.join(path, "init.scope")
        os.mkdir(leaf)
    except BaseException:
        _remove_container_cgroup(path, timeout=0)
        raise
    return leaf


def _remove_container_cgroup(
    path: str, timeout: float = _CGROUP_REMOVE_TIMEOUT
) -> None:
    """Kill everything left in a container's cgroup and remove it (best effort).

    *path* is the container's cgroup or its ``init.scope`` leaf.
    """
    if os.path.basename(path) == "init.scope":
        path = os.path.dirname(path)
    if not os.path.isdir(path):
        return
    try:
        # Processes the instance stop left behind (e.g. detached from an exec).
        with open(os.path.join(path, "cgroup.kill"), "w") as f:
            f.write("1\n")
    except OSError:
        logger.debug("cgroup.kill failed for %s", path, exc_info=True)
    deadline = time.monotonic() + timeout
    while True:
        directories = [path]
        for parent, children, _ in os.walk(path):
            directories.extend(os.path.join(parent, child) for child in children)
        try:
            # Children first; a cgroup can only be removed once empty.
            for directory in sorted(directories, key=len, reverse=True):
                os.rmdir(directory)
            return
        except FileNotFoundError:
            return
        except OSError:
            if time.monotonic() >= deadline:
                logger.warning("Unable to remove cgroup %s", path, exc_info=True)
                return
            time.sleep(0.05)


def _wrap_in_cgroup(cmd: list[str], leaf: str) -> list[str]:
    """Run *cmd* inside the cgroup leaf *leaf* on the worker.

    A launched process starts in the worker's cgroup. The shell moves only
    itself into the container's leaf, then becomes *cmd*, so everything the
    command starts inherits the container's limits.
    """
    script = (
        'echo $$ > "$1/cgroup.procs" || '
        '{ echo "agentbox: cannot enter cgroup $1" >&2; exit 125; }; '
        'shift; exec "$@"'
    )
    return ["sh", "-c", script, "agentbox-cgroup", leaf, *cmd]


class _ContainerActor(Actor):
    """Monarch actor that manages an Apptainer instance on a remote compute node.

    All methods execute on the remote node where the ProcMesh worker lives.
    The actor handles instance lifecycle and staging directory management.
    """

    @endpoint
    def start_instance(
        self,
        image: str,
        name: str,
        start_args: list[str],
        env: dict[str, str],
        binds: list[str],
        timeout: float | None = None,
        apptainer_config_path: str | None = None,
        cgroup: ApptainerCgroupOptions | None = None,
        cgroup_name: str | None = None,
    ) -> str | None:
        """Start an Apptainer instance on the remote node.

        Args:
            image: Image path or URI passed to ``apptainer instance start``.
            name: Name assigned to the Apptainer instance.
            start_args: Effective arguments passed to ``instance start``.
            env: Variables explicitly injected into the container via ``--env``.
            binds: Bind-mount specifications passed via ``--bind``.
            apptainer_config_path: Config file path on the remote worker.
            cgroup: Limits for a per-container cgroup under the worker's
                delegated cgroup root.
            cgroup_name: Name of that cgroup; required with *cgroup*.

        Returns:
            The cgroup leaf holding the instance, which every ``exec`` must
            enter, or ``None`` without *cgroup*.
        """
        cmd = _build_start_cmd(
            image,
            name,
            start_args,
            env,
            binds,
            apptainer_config_path=apptainer_config_path,
        )
        leaf: str | None = None
        if cgroup is not None:
            if cgroup_name is None:
                raise ValueError("cgroup_name is required with cgroup")
            leaf = _create_container_cgroup(cgroup_name, cgroup)
            cmd = _wrap_in_cgroup(cmd, leaf)
        try:
            _ContainerActor._run_start(cmd, name, timeout, apptainer_config_path)
        except BaseException:
            if leaf is not None:
                _remove_container_cgroup(leaf)
            raise
        return leaf

    @staticmethod
    def _run_start(
        cmd: list[str],
        name: str,
        timeout: float | None,
        apptainer_config_path: str | None,
    ) -> None:
        """Run ``apptainer instance start`` and translate its failures."""
        import subprocess as _sp
        import time as _time

        logger.info(
            "Container phase started phase=boot instance=%s "
            "timeout_seconds=%s command=%s",
            name,
            timeout,
            _format_apptainer_command_for_log(cmd),
        )
        started_at = _time.monotonic()
        try:
            # Keep the host environment for Apptainer/GPU/module setup;
            # the command's --cleanenv prevents it from entering the container.
            _sp.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except FileNotFoundError:
            raise ApptainerNotFoundError(
                "apptainer binary not found on the target node. "
                "Ensure Apptainer is installed and available in PATH."
            ) from None
        except _sp.TimeoutExpired:
            elapsed = _time.monotonic() - started_at
            try:
                _sp.run(
                    _apptainer_command(
                        "instance",
                        "stop",
                        name,
                        config_path=apptainer_config_path,
                    ),
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except (OSError, _sp.SubprocessError) as stop_error:
                logger.warning(
                    "Unable to stop instance after boot timeout instance=%s error=%s",
                    name,
                    stop_error,
                )
            logger.error(  # noqa: TRY400 - TimeoutExpired contains raw --env values.
                "Container phase failed phase=boot instance=%s "
                "elapsed_seconds=%.3f timeout_seconds=%s reason=timeout",
                name,
                elapsed,
                timeout,
            )
            raise RuntimeError(
                f"Apptainer instance start timed out after {elapsed:.1f}s "
                f"(timeout={timeout}s) for {name}"
            ) from None
        except _sp.CalledProcessError as e:
            elapsed = _time.monotonic() - started_at
            logger.exception(
                "Container phase failed phase=boot instance=%s "
                "elapsed_seconds=%.3f timeout_seconds=%s reason=exit_%d\n"
                "stdout: %s\nstderr: %s",
                name,
                elapsed,
                timeout,
                e.returncode,
                e.stdout,
                e.stderr,
            )
            # Re-raise as a RuntimeError whose message includes stderr.
            # CalledProcessError.__str__ only shows command + rc, so the
            # stderr is invisible across the Monarch actor boundary
            # (which only carries the exception message, not logger
            # output). RuntimeError carries the full message verbatim.
            stdout_s = (e.stdout or "").strip() or "(empty)"
            stderr_s = (e.stderr or "").strip() or "(empty)"
            raise RuntimeError(
                f"apptainer instance start failed (rc={e.returncode})\n"
                f"stdout:\n{stdout_s}\nstderr:\n{stderr_s}"
            ) from e
        elapsed = _time.monotonic() - started_at
        logger.info(
            "Container phase completed phase=boot instance=%s "
            "elapsed_seconds=%.3f timeout_seconds=%s",
            name,
            elapsed,
            timeout,
        )

    @endpoint
    def stop_instance(
        self,
        name: str,
        apptainer_config_path: str | None = None,
        cgroup_path: str | None = None,
    ) -> None:
        """Stop an instance and wait until it is no longer listed.

        Once it is gone, kill anything left in its cgroup (*cgroup_path*, as
        returned by :meth:`start_instance`) and remove the cgroup. A stop that
        fails keeps the cgroup for the retry.
        """
        import json as _json
        import subprocess as _sp

        cmd = _apptainer_command(
            "instance", "stop", name, config_path=apptainer_config_path
        )
        logger.info("Stopping Apptainer instance: %s", name)
        timeout = 60.0
        deadline = time.monotonic() + timeout
        try:
            stopped = _sp.run(cmd, capture_output=True, text=True, timeout=timeout)
        except _sp.TimeoutExpired as exc:
            raise RuntimeError(
                f"Apptainer shutdown timed out after {timeout:g}s for {name}"
                f"\nstop stderr: {_subprocess_output_text(exc.stderr)}"
            ) from exc

        last_status_error: str | None = None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                detail = (
                    f"\nlast status error: {last_status_error}"
                    if last_status_error is not None
                    else ""
                )
                raise RuntimeError(
                    f"Apptainer shutdown timed out after {timeout:g}s for {name}"
                    f"\nstop stderr: {_subprocess_output_text(stopped.stderr)}"
                    f"{detail}"
                )

            try:
                result = _sp.run(
                    _apptainer_command(
                        "instance",
                        "list",
                        "--json",
                        config_path=apptainer_config_path,
                    ),
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=remaining,
                )
                payload = _json.loads(result.stdout)
                instances = payload["instances"]
                if not isinstance(instances, list) or any(
                    not isinstance(row, dict)
                    or not isinstance(row.get("instance"), str)
                    for row in instances
                ):
                    raise ValueError("invalid instances")
            except _sp.TimeoutExpired as exc:
                last_status_error = (
                    f"instance list timed out: {exc}; stderr: "
                    f"{_subprocess_output_text(exc.stderr)}"
                )
            except _sp.CalledProcessError as exc:
                last_status_error = (
                    f"instance list exited with rc={exc.returncode}: "
                    f"{_subprocess_output_text(exc.stderr)}"
                )
            except (_json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                last_status_error = f"invalid instance list: {exc}"
            else:
                last_status_error = None
                if not any(row["instance"] == name for row in instances):
                    if stopped.returncode:
                        logger.warning(
                            "Instance %s is absent after stop exited with rc=%s: %s",
                            name,
                            stopped.returncode,
                            _subprocess_output_text(stopped.stderr),
                        )
                    if cgroup_path is not None:
                        _remove_container_cgroup(cgroup_path)
                    return

            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

    @endpoint
    def is_running(self, name: str, apptainer_config_path: str | None = None) -> bool:
        """Check whether the named instance is listed by ``apptainer instance list``."""
        import json as _json
        import subprocess as _sp

        try:
            result = _sp.run(
                _apptainer_command(
                    "instance",
                    "list",
                    "--json",
                    config_path=apptainer_config_path,
                ),
                capture_output=True,
                text=True,
                check=True,
            )
            data = _json.loads(result.stdout)
            instances = data.get("instances") or []
            return any(inst.get("instance") == name for inst in instances)
        except (_sp.CalledProcessError, _json.JSONDecodeError):
            return False

    @endpoint
    def create_staging_dir(self, prefix: str) -> str:
        """Create a temporary directory on the remote node and return its path."""
        import os as _os
        import sys as _sys
        import tempfile as _tmp

        # On macOS, Apptainer runs inside a Lima VM that mounts $HOME but not
        # /var/folders (the default macOS TMPDIR), so a staging dir under
        # TMPDIR cannot be bind-mounted into the container. Place it under
        # ~/.agentbox/tmp/ which is Lima-visible.
        parent: str | None = None
        if _sys.platform == "darwin":
            parent = _os.path.join(_os.path.expanduser("~"), ".agentbox", "tmp")
            _os.makedirs(parent, exist_ok=True)
        return _tmp.mkdtemp(prefix=prefix, dir=parent)

    @endpoint
    def cleanup_staging_dir(self, path: str) -> None:
        """Remove a staging directory on the remote node."""
        import shutil as _shutil

        _shutil.rmtree(path, ignore_errors=True)


class Container(ExecutionTarget):
    """An Apptainer instance on a :class:`Machine`, running every command inside it.

    ``run``, ``spawn``, ``upload``, and ``download`` behave as on a Machine but
    execute inside the instance via ``apptainer exec``; Monarch itself stays on
    the host, so images need no AgentBox dependencies.

    **Environment.** Both ``instance start`` and ``exec`` use ``--cleanenv``:
    the container sees only the image's ``%environment``, then the
    constructor's ``env``, then per-call ``env`` (later wins). ``PATH`` is not
    injected, so the image's own ``PATH`` applies.

    **Isolation.** :class:`ApptainerOptions` defaults to ``--containall`` and
    ``--no-home``; set ``network="none"`` for a loopback-only network.
    ``ApptainerOptions(cgroup=ApptainerCgroupOptions(...))`` caps the memory
    and CPU of the instance and every command run in it.

    **Files.** :meth:`start` binds a private worker-side staging directory at
    the same path inside the container; uploads and downloads move through it.
    The host reads and writes copies only in a second directory the container
    cannot reach, and moves them across with a rename, which never follows a
    symlink the container may have planted.
    Directories cross as one tar archive, packed and unpacked by the image's
    ``tar``, so the host never walks a tree the container can change.

    **Working directory.** ``cwd`` becomes ``--pwd`` for every command unless
    a call passes its own. When the path is not already a bind target, a fresh
    writable worker directory is bound there, because image filesystems are
    read-only.

    Args:
        machine: A :class:`Machine` whose ProcMesh is on the target compute node.
        image: Path to the SIF image or Docker URI on the remote node.
        instance_name: Name for the Apptainer instance (auto-generated if ``None``).
        options: Named Apptainer options (GPU, isolation, etc.).  Use
            ``options`` for all Apptainer flags.
        apptainer_config_path: Path to an Apptainer config file on the remote
            worker. Passed as the global ``--config`` option for every command
            in this container's lifecycle.
        env: Environment variables propagated into the container.  Passed via
            ``--env`` to both ``instance start`` and every ``exec``; the host
            environment is fully scrubbed by ``--cleanenv`` before these are
            applied.  Does not include ``PATH`` by default — see above.
        bind_mounts: Bind-mount specs as ``"src:dst"`` strings or
            :class:`BindMount` objects (which also expose the ``ro``/``rw``
            access option).  ``src`` must exist on the remote compute node.
        cwd: Default working directory inside the container.
    """

    def __init__(
        self,
        machine: Machine,
        image: str,
        *,
        instance_name: str | None = None,
        options: ApptainerOptions | None = None,
        apptainer_config_path: str | None = None,
        env: dict[str, str] | None = None,
        bind_mounts: list[str | BindMount] | None = None,
        cwd: str | None = None,
        start_timeout: float | None = None,
    ) -> None:
        self._machine = machine
        self._image = image
        self._instance_name = instance_name or f"agentbox-ctr-{uuid.uuid4().hex[:8]}"
        self._options = options or ApptainerOptions()
        self._apptainer_config_path = apptainer_config_path
        self._apptainer_args: list[str] = self._options.to_exec_args()
        self._apptainer_start_args: list[str] = self._options.to_start_args()
        self._env: dict[str, str] = dict(env) if env else {}
        # Warn about env vars that apptainer cannot handle via --env:
        #   - names containing "%%" (bash exported functions, e.g. BASH_FUNC_foo%%)
        #   - values containing newlines (break the key=value format on the command line)
        _bad_env_keys = [k for k in self._env if "%%" in k or "\n" in self._env[k]]
        if _bad_env_keys:
            raise ValueError(
                f"Container env contains {len(_bad_env_keys)} variable(s) that apptainer will reject "
                f"via --env (names with '%%' or values with newlines): {_bad_env_keys}. "
                "Filter these out before constructing Container (e.g. pass only "
                "POSIX-identifier keys whose values are single-line)."
            )
        self._bind_mounts: list[str] = [_normalize_bind(m) for m in bind_mounts or []]
        # User binds plus the staging and cwd binds added by start().
        self._bind_mounts_effective: list[str] = list(self._bind_mounts)
        self._cwd = cwd
        self._staging_dir: str | None = None
        self._host_dir: str | None = None  # worker-only side of every file copy
        self._cwd_dir: str | None = None  # worker-side tmpdir bound to self._cwd
        self._running = False
        self._start_timeout = start_timeout
        # Worker-side cgroup leaf holding the instance (see ApptainerOptions.cgroup).
        self._cgroup_name = f"agentbox-{self._instance_name}-{uuid.uuid4().hex[:6]}"
        self._cgroup_path: str | None = None

        # Lazily spawned actor on first start().
        self._actor_mesh: ActorMesh[_ContainerActor] | None = None
        # Schema name of the container actor, for attributing Monarch faults.
        self._actor_name: str | None = None

    @property
    def staging_dir(self) -> str:
        """The staging directory on the remote node (available after :meth:`start`)."""
        if self._staging_dir is None:
            raise RuntimeError("Container not started — call start() first")
        return self._staging_dir

    @property
    def instance_name(self) -> str:
        """The Apptainer instance name."""
        return self._instance_name

    def _start_cmd(self, start_args: list[str] | None = None) -> list[str]:
        """Build the effective ``apptainer instance start`` command."""
        return _build_start_cmd(
            self._image,
            self._instance_name,
            self._apptainer_start_args if start_args is None else start_args,
            self._env,
            self._bind_mounts_effective,
            apptainer_config_path=self._apptainer_config_path,
        )

    def _ensure_actor(self) -> ActorMesh[_ContainerActor]:
        if self._actor_mesh is None:
            from agentbox.actors.mesh_schema import make_name

            name = make_name("container", uuid.uuid4().hex[:8])
            self._actor_mesh = self._machine.proc_mesh.spawn(name, _ContainerActor)
            self._actor_name = name
        return self._actor_mesh

    def start(self) -> None:
        """Start the Apptainer instance on the remote node."""

        actor = self._ensure_actor()

        # Create staging dir on the remote node.
        self._staging_dir = actor.create_staging_dir.choose("agentbox-staging-").get()
        self._host_dir = actor.create_staging_dir.choose("agentbox-host-").get()

        # Add staging dir bind mount.
        staging_bind = f"{self._staging_dir}:{self._staging_dir}"
        effective_binds = list(self._bind_mounts)
        if staging_bind not in effective_binds:
            effective_binds.append(staging_bind)

        # If a working directory was requested, bind a writable tmpdir from the
        # worker node to self._cwd.  The base SIF filesystem is read-only squashfs
        # and --fakeroot is ignored on apptainer exec into a running instance, so
        # mkdir inside the container fails.  A host-side bind mount is the fix.
        if self._cwd and not any(_bind_dst(b) == self._cwd for b in effective_binds):
            self._cwd_dir = actor.create_staging_dir.choose("agentbox-cwd-").get()
            effective_binds.append(f"{self._cwd_dir}:{self._cwd}")
        self._bind_mounts_effective = effective_binds
        start_args = list(self._apptainer_start_args)
        logger.info(
            "Starting container: %s",
            _format_apptainer_command_for_log(self._start_cmd(start_args)),
        )

        leaf = actor.start_instance.choose(
            self._image,
            self._instance_name,
            start_args,
            self._env,
            effective_binds,
            self._start_timeout,
            self._apptainer_config_path,
            *self._cgroup_start_args(),
        ).get()
        self._cgroup_path = leaf if self._options.cgroup is not None else None
        self._running = True
        self._register_with_machine()

    async def astart(self) -> None:
        """Async-native counterpart of :meth:`start` (awaits the lifecycle RPCs)."""

        actor = self._ensure_actor()

        self._staging_dir = await actor.create_staging_dir.choose("agentbox-staging-")
        self._host_dir = await actor.create_staging_dir.choose("agentbox-host-")

        staging_bind = f"{self._staging_dir}:{self._staging_dir}"
        effective_binds = list(self._bind_mounts)
        if staging_bind not in effective_binds:
            effective_binds.append(staging_bind)

        if self._cwd and not any(_bind_dst(b) == self._cwd for b in effective_binds):
            self._cwd_dir = await actor.create_staging_dir.choose("agentbox-cwd-")
            effective_binds.append(f"{self._cwd_dir}:{self._cwd}")
        self._bind_mounts_effective = effective_binds
        start_args = list(self._apptainer_start_args)
        logger.info(
            "Starting container: %s",
            _format_apptainer_command_for_log(self._start_cmd(start_args)),
        )

        leaf = await actor.start_instance.choose(
            self._image,
            self._instance_name,
            start_args,
            self._env,
            effective_binds,
            self._start_timeout,
            self._apptainer_config_path,
            *self._cgroup_start_args(),
        )
        self._cgroup_path = leaf if self._options.cgroup is not None else None
        self._running = True
        self._register_with_machine()

    def _cgroup_start_args(self) -> tuple[ApptainerCgroupOptions, str] | tuple[()]:
        """Extra ``start_instance`` arguments when cgroup limits are requested."""
        if self._options.cgroup is None:
            return ()
        return (self._options.cgroup, self._cgroup_name)

    def _cgroup_stop_args(self) -> tuple[str] | tuple[()]:
        """Extra ``stop_instance`` arguments for an instance in its own cgroup."""
        return () if self._cgroup_path is None else (self._cgroup_path,)

    def _register_with_machine(self) -> None:
        # Releasing the Machine stops containers left running (see release()).
        with self._machine._lifecycle_lock:
            self._machine._containers.add(self)

    def _unregister_from_machine(self) -> None:
        with self._machine._lifecycle_lock:
            self._machine._containers.discard(self)

    def _needs_teardown(self) -> bool:
        return self._running or any(
            d is not None for d in (self._staging_dir, self._cwd_dir, self._host_dir)
        )

    def _take_actor_mesh(self) -> ActorMesh[_ContainerActor] | None:
        """Detach the actor mesh for the caller to stop, once the instance is down.

        A running instance keeps its mesh so that a failed stop can be retried.
        """
        if self._running:
            return None
        actor, self._actor_mesh = self._actor_mesh, None
        return actor

    def stop(self) -> None:
        """Stop the Apptainer instance and clean up the staging directories.

        For a running container, confirm shutdown before staging cleanup. Retain
        its state on stop failure so shutdown can be retried. Directory cleanup
        remains best-effort; attempt both RPCs and retain paths on reported errors.
        Once the instance is down, also stop the container's worker-side actor.
        Lifecycle calls (``start``/``stop``/``is_running``) on one container must
        not run concurrently.
        """
        if self._actor_mesh is None and not self._needs_teardown():
            return
        # The actor is gone here only after an earlier stop brought the instance
        # down (and stopped its actor) but a cleanup RPC failed, leaving that
        # directory's path set. Spawn a fresh actor to finish the cleanup; it is
        # stopped again below.
        actor = self._ensure_actor()

        first_error: Exception | None = None

        if self._running:
            actor.stop_instance.choose(
                self._instance_name,
                self._apptainer_config_path,
                *self._cgroup_stop_args(),
            ).get()
            self._cgroup_path = None
            self._running = False
            self._unregister_from_machine()

        if self._staging_dir is not None:
            try:
                actor.cleanup_staging_dir.choose(self._staging_dir).get()
            except Exception as exc:
                first_error = first_error or exc
            else:
                self._staging_dir = None

        if self._cwd_dir is not None:
            try:
                actor.cleanup_staging_dir.choose(self._cwd_dir).get()
            except Exception as exc:
                first_error = first_error or exc
            else:
                self._cwd_dir = None

        if self._host_dir is not None:
            try:
                actor.cleanup_staging_dir.choose(self._host_dir).get()
            except Exception as exc:
                first_error = first_error or exc
            else:
                self._host_dir = None

        Machine._stop_mesh(self._take_actor_mesh())
        if first_error is not None:
            raise first_error

    async def astop(self) -> None:
        """Async-native counterpart of :meth:`stop` (awaits the cleanup RPCs)."""
        if self._actor_mesh is None and not self._needs_teardown():
            return
        # The actor is gone here only after an earlier stop brought the instance
        # down (and stopped its actor) but a cleanup RPC failed, leaving that
        # directory's path set. Spawn a fresh actor to finish the cleanup; it is
        # stopped again below.
        actor = self._ensure_actor()

        first_error: Exception | None = None

        if self._running:
            await actor.stop_instance.choose(
                self._instance_name,
                self._apptainer_config_path,
                *self._cgroup_stop_args(),
            )
            self._cgroup_path = None
            self._running = False
            self._unregister_from_machine()

        if self._staging_dir is not None:
            try:
                await actor.cleanup_staging_dir.choose(self._staging_dir)
            except Exception as exc:
                first_error = first_error or exc
            else:
                self._staging_dir = None

        if self._cwd_dir is not None:
            try:
                await actor.cleanup_staging_dir.choose(self._cwd_dir)
            except Exception as exc:
                first_error = first_error or exc
            else:
                self._cwd_dir = None

        if self._host_dir is not None:
            try:
                await actor.cleanup_staging_dir.choose(self._host_dir)
            except Exception as exc:
                first_error = first_error or exc
            else:
                self._host_dir = None

        await Machine._astop_mesh(self._take_actor_mesh())
        if first_error is not None:
            raise first_error

    def _exec_prefix(
        self,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> list[str]:
        """Build the ``apptainer exec`` prefix for this container."""
        return _build_exec_prefix(
            self._instance_name,
            apptainer_config_path=self._apptainer_config_path,
            instance_env=self._env,
            apptainer_args=self._apptainer_args,
            bind_mounts=self._bind_mounts_effective,
            env=env,
            cwd=cwd,
        )

    @property
    def _proc_mesh_for_exec(self) -> ProcMesh:
        return self._machine.proc_mesh

    def _exec_task_pool(self) -> TaskPool:
        return self._machine._ensure_task_pool()

    def _host_argv(
        self, argv: list[str], env: dict[str, str] | None, cwd: str | None
    ) -> tuple[list[str], str | None]:
        # env/cwd apply inside the container via ``--env``/``--pwd``; the host
        # ``apptainer`` launcher keeps the worker's own environment.
        cmd = self._exec_prefix(env=env, cwd=cwd or self._cwd) + argv
        if self._cgroup_path is not None:
            # A new exec starts in the worker's cgroup, not the instance's.
            cmd = _wrap_in_cgroup(cmd, self._cgroup_path)
        logger.debug(
            "Executing Apptainer command: %s", _format_apptainer_command_for_log(cmd)
        )
        return cmd, None

    def is_running(self) -> bool:
        """Check whether the Apptainer instance is running on the remote node."""
        if self._actor_mesh is None and not self._running:
            # Stopped (or never started): don't spawn an actor nothing would stop.
            return False
        actor = self._ensure_actor()
        return bool(
            actor.is_running.choose(
                self._instance_name, self._apptainer_config_path
            ).get()
        )

    # Files cross the container boundary through the staging directory, which
    # is the same path on the worker host and inside the container. The
    # container can replace anything in it at any moment, so the Machine only
    # copies to and from the host directory, and one host command renames the
    # copy across and runs the ``apptainer exec`` step that moves it between
    # the staging directory and its in-container path. A directory is packed
    # on the client or in the container, never by the host.

    def _copy_paths(self, path: str) -> tuple[str, str]:
        """Return the (staging, host) paths for one copy of *path*."""
        if self._host_dir is None:
            raise RuntimeError("Container not started — call start() first")
        # A unique name keeps concurrent copies of same-named files apart.
        name = f"{uuid.uuid4().hex}-{os.path.basename(path)}"
        return (
            os.path.join(self.staging_dir, name),
            os.path.join(self._host_dir, name),
        )

    def _via_host(
        self,
        script: str,
        first: str,
        second: str,
        argv: list[str],
        cwd: str | None = None,
    ) -> list[str]:
        """Return a host command running *script* around in-container *argv*."""
        host_argv, _ = self._host_argv(argv, None, cwd)
        return ["sh", "-c", script, "sh", first, second, *host_argv]

    def _give(self, held: str, staged: str, script: str, remote_path: str) -> list[str]:
        return self._via_host(
            _HOST_GIVE, held, staged, ["sh", "-c", script, "sh", staged, remote_path]
        )

    def _take(self, remote_path: str, staged: str, held: str) -> list[str]:
        return self._via_host(
            _HOST_TAKE,
            staged,
            held,
            ["sh", "-c", _STAGE, "sh", remote_path, staged],
            cwd="/",
        )

    @staticmethod
    def _check_copy(result: CompletedProcess[str] | CompletedProcess[bytes]) -> None:
        if result.returncode != 0:
            raise FileCopyError(
                f"container file copy failed: {_subprocess_output_text(result.stderr)}"
            )

    def upload(self, local_path: str, remote_path: str) -> None:
        staged, held = self._copy_paths(local_path)
        try:
            if not os.path.isdir(local_path):
                self._machine.upload(local_path, held)
                script = _PLACE
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    archive = os.path.join(tmp, "upload.tar")
                    tree_archive.pack(local_path, archive)
                    self._machine.upload(archive, held)
                script = _UNPACK
            self._check_copy(
                self._machine.run(self._give(held, staged, script, remote_path))
            )
        except BaseException:
            # A successful step consumed both copies; a failed one may not have.
            try:
                self._machine.run(["rm", "-rf", staged, held])
            except Exception:
                logger.warning("Could not remove failed upload %s", held, exc_info=True)
            raise

    def download(self, remote_path: str, local_path: str) -> None:
        staged, held = self._copy_paths(remote_path)
        try:
            result = self._machine.run(self._take(remote_path, staged, held))
            if result.returncode != _STAGED_DIRECTORY:
                self._check_copy(result)
                self._machine.download(held, local_path)
                return
            with tempfile.TemporaryDirectory() as tmp:
                archive = os.path.join(tmp, "download.tar")
                self._machine.download(held, archive)
                tree_archive.unpack(archive, local_path)
        finally:
            self._machine.run(["rm", "-rf", staged, held])

    async def aupload(self, local_path: str, remote_path: str) -> None:
        """Async-native counterpart of :meth:`upload`."""
        staged, held = self._copy_paths(local_path)
        try:
            if not os.path.isdir(local_path):
                await self._machine.aupload(local_path, held)
                script = _PLACE
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    archive = os.path.join(tmp, "upload.tar")
                    await asyncio.to_thread(tree_archive.pack, local_path, archive)
                    await self._machine.aupload(archive, held)
                script = _UNPACK
            self._check_copy(
                await self._machine.arun(self._give(held, staged, script, remote_path))
            )
        except BaseException:
            try:
                await self._machine.arun(["rm", "-rf", staged, held])
            except Exception:
                logger.warning("Could not remove failed upload %s", held, exc_info=True)
            raise

    async def adownload(self, remote_path: str, local_path: str) -> None:
        """Async-native counterpart of :meth:`download`."""
        staged, held = self._copy_paths(remote_path)
        try:
            result = await self._machine.arun(self._take(remote_path, staged, held))
            if result.returncode != _STAGED_DIRECTORY:
                self._check_copy(result)
                await self._machine.adownload(held, local_path)
                return
            with tempfile.TemporaryDirectory() as tmp:
                archive = os.path.join(tmp, "download.tar")
                await self._machine.adownload(held, archive)
                await asyncio.to_thread(tree_archive.unpack, archive, local_path)
        finally:
            await self._machine.arun(["rm", "-rf", staged, held])

    def __enter__(self) -> Container:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    async def __aenter__(self) -> Container:
        await self.astart()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.astop()
