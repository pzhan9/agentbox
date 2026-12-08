# AgentBox sandboxes for RL frameworks

This directory shows AgentBox as the sandbox for agentic RL: every rollout runs in
its own AgentBox container. It holds framework-agnostic helpers (`common/`) and one
directory per RL framework.

| Path | What it is |
| --- | --- |
| `common/build_images.py` | Builds task images (SIFs) from TerminalBench Dockerfiles and TMax `setup.sh`, per architecture |
| `common/task_provisioner.py`, `common/images.py` | Container pool provisioner: prebuilt SIF per host architecture, per-box overlay, cgroup cap, private network (`agentbox.applications.private_network`) |
| `common/agentbox_service.sbatch` | A standalone AgentBox container pool (Slurm workers + this provisioner) for one RL run |
| `common/verifiers_runtime.py` | Verifiers 0.4.1 runtime that leases a container per rollout from the service |

More frameworks (Miles, prime-rl) are planned. The helpers here use only public
AgentBox APIs. Run from the repo root (or put it on `PYTHONPATH`) so `rl.*`
imports.

## Task images

Agent tasks ship as Docker images, but AgentBox runs SIFs, and TerminalBench's
published images are amd64-only. `build_images.py` builds SIFs from task sources on
a node of the target architecture:

- TerminalBench 2.0: each task's `environment/Dockerfile` is converted to an
  Apptainer definition (multi-stage builds, `COPY --from` a stage or an image,
  every RUN/COPY replayed in order).
- TMax: every image is `ubuntu:22.04` plus the task's `setup.sh` from AI2's
  `task-data.tar.gz`.
- Every image gets `tmux`/`asciinema` (Harbor's agent setup expects them) and apt
  configured to download as root (some clusters only give the submitting uid
  egress).

```bash
python -m rl.common.build_images --dataset tb2 \
    --tasks ~/.cache/harbor/local_terminal-bench-2-0 --out $SIF_DIR --check
python -m rl.common.build_images --dataset tmax \
    --tasks ~/.cache/harbor/local_tmax_v1 --tmax-task-data task-data.tar.gz \
    --out $SIF_DIR --only touched_tasks.txt --check
```

Images land at `$SIF_DIR/<arch>/<image key>.sif` (image key: the task's Docker
image with `/` and `:` replaced by `_`) with a `.json` sidecar holding the task's
working directory, which TerminalBench's `task.toml` doesn't record. `--check`
grades each image in an AgentBox container: TerminalBench runs the reference
solution and expects reward 1, TMax (no reference solutions) expects a clean 0 on
the untouched task.

On fair-cw (domain-allowlisted egress) 82 of 89 TerminalBench 2.0 images build; the
7 failures are blocked downloads (notofonts.github.io, distro.ibiblio.org,
archive.org), the EOL Debian bullseye-security archive and a deleted GitHub repo.
All 32 local TMax tasks build on both aarch64 and x86_64.

## Sandbox service

RL frameworks run rollouts in many processes. Instead of every process owning
AgentBox machines, one AgentBox container pool owns the hosts and the boxes, and
rollouts lease boxes from it over its REST API (see [container pool README](../src/agentbox/applications/container_pool/README.md)):

```python
from agentbox.applications.container_pool import ContainerPoolClient, ContainerSpec

# Reads $AGENTBOX_CONTAINER_POOL_FILE.
async with await ContainerPoolClient.afrom_env(wait=600) as client:
    ref = await client.aacquire_container(
        ContainerSpec(image="alexgshaw/fix-git:20251031", cpus=1, memory_gb=2)
    )
    result = await ref.arun(["bash", "-lc", "git status"])
    await client.arelease_container(ref)
```

With `TaskProvisioner` the service turns the task's Docker image name and declared
resources into a box: the prebuilt SIF for the host's architecture (and its recorded
working directory), a writable overlay, a cgroup capped at the declared CPUs and 1.5x
the memory, and a private network. Run it standalone with `agentbox_service.sbatch`,
or inside a Monarch program with `start_container_pool` (TitanRL's colocated
mode).
