# AgentBox sandboxes for TitanRL's TerminalBench recipe

This example uses AgentBox as the sandbox for every rollout of
[TitanRL](https://github.com/pytorch/torchtitan)'s TerminalBench recipe
(`torchtitan_recipes/rl/verifiers_terminal_bench.py`). TitanRL runs agents through
[Verifiers](https://github.com/PrimeIntellect-ai/verifiers) 0.4.1; this example plugs
in through Verifiers' `CustomRuntimeConfig`, so a recipe only swaps the agent's
runtime and the rollout worker class (and, colocated, the actor system). TitanRL
itself is unchanged. Shared pieces live in [`../common`](../README.md).

Rollout workers lease one box per rollout from an AgentBox container pool
([container pool README](../../src/agentbox/applications/container_pool/README.md)) over its REST API. Deployments:

- **Mode A, standalone service.** `rl/common/agentbox_service.sbatch` runs as its own
  Slurm job next to the RL job (e.g. on CPU nodes): it leases AgentBox workers from a
  Slurm array and writes its URL and token to a service file the RL job reads. The
  RL job keeps TitanRL's own actor system.
- **Mode B, colocated** (`ColocatedActorSystem`). The service runs inside the RL job
  over one AgentBox proc per generator host (spawned through Monarch), using the CPUs
  vLLM leaves idle.

## Architecture

```
RL job (TitanRL controller = Monarch root client)
 ├─ [mode B] ColocatedActorSystem: AgentBox procs on generator hosts + container pool
 └─ AgentBoxVerifiersRolloutWorker x W
      ├─ model endpoint: Verifiers custom tunnel on <routable ip>:<base+rank>
      └─ Verifiers env (stock) -> agent.runtime = AgentBoxRuntimeConfig
           └─ AgentBoxBackend: one box per rollout, leased over HTTP

AgentBox container pool ([mode A] its own job | [mode B] in the RL job)
 └─ TaskProvisioner per host: prebuilt SIF, overlay, cgroup cap, private network
```

| File | What it does |
| --- | --- |
| `worker.py` | Rollout worker: connects to the service, serves the model endpoint |
| `actor_system.py` | Mode B: AgentBox procs on generator hosts, the service, its fault hook, stop order |
| `wiring.py` | Pure helpers shared by the above |
| `recipes.py` | TitanRL recipes |

## Prerequisites

- A Slurm cluster with Apptainer and working `--fakeroot` on the AgentBox hosts.
- Slurm cgroup v2 delegation for per-box caps (`SLURM_CGROUP_DELEGATE=1`). Without
  it, set `AGENTBOX_CGROUP=0` (colocated recipes) or
  `PROVISIONER_KWARGS='{"sif_dir": "...", "cgroup": false}'` (standalone service).
- TitanRL's RL environment (`scripts/install_rl_env.sh` in torchtitan) with
  `torchmonarch==0.8.1`, `verifiers==0.4.1`, `harbor==0.24.0` and this repo installed.
- Task images built with `rl/common/build_images.py` (see [`../README.md`](../README.md)).
- Mode A on hosts of another CPU architecture (on fair-cw: aarch64 GPU nodes, x86 CPU
  nodes) needs a venv of that architecture for the service and its workers, and SIFs
  built for it. The RL job only speaks HTTP to the service.

## Run

Mode A (standalone service): start the service, then the RL job; one service per run.

```bash
sbatch --account=<acct> --qos=<qos> \
    --export=ALL,SERVICE_FILE=/shared/run1.service.json,VENV=/shared/venv-x86,SIF_DIR=$SIF_DIR,NUM_WORKERS=8 \
    rl/common/agentbox_service.sbatch
AGENTBOX_CONTAINER_POOL_FILE=/shared/run1.service.json python -m torchtitan.rl.actors.monarch.launcher.submit \
    --module rl.titan_rl.recipes --config agentbox_smoke_standalone_slurm
```

Rollout workers wait for the service. The service stops (and removes the file)
on `scancel`, or after `IDLE_TIMEOUT` seconds without requests once the RL job ends.

Mode B (colocated): one job.

```bash
AGENTBOX_SIF_DIR=$SIF_DIR python -m torchtitan.rl.actors.monarch.launcher.submit \
    --module rl.titan_rl.recipes --config agentbox_smoke_colocated_slurm
```

The colocated Slurm recipes set `SLURM_CGROUP_DELEGATE=1` in the launcher env so
Monarch's worker step gets a delegated cgroup for per-box caps.

Single-host runs use the recipe names without `_slurm` through
`python -m torchtitan.rl.train --module rl.titan_rl.recipes --config <name>`.
The 9B recipes are `rl_grpo_qwen35_9b_terminal_bench_agentbox_{standalone,colocated}_slurm`.

### Notes for fair-cw-like clusters

- Submit from a clean shell, or unset inherited `http(s)_proxy`, `no_proxy` and
  `UCX_*` variables: interactive environments (e.g. agent sandboxes) set values
  that compute nodes can't use, and `sbatch` exports them into the job.
- TitanRL's NIXL weight sync needs `export UCX_TLS=rc,cuda_copy,self,sm` there:
  `UCX_TLS=tcp` is rejected with GPUs present, and UCX's TCP transport fails to
  bind on the nodes' IPv6 interfaces.
- Egress is a domain allowlist and only the submitting uid gets it; boxes run as
  root via `--fakeroot` (mapped to the user).

## Isolation model

| Aspect | How |
| --- | --- |
| Filesystem, `/tmp`, `$HOME`, PIDs, IPC | AgentBox default `--containall` |
| Writable layer | per-box overlay directory on node-local disk, removed at release |
| Network | private network namespace; the box's `127.0.0.1:3128` reaches a per-host proxy, nothing else leaves the box |
| Memory / CPU | per-box cgroup under the Slurm-delegated root: 1.5x the task's declared memory (swap off), the task's declared CPUs |
| GPUs | none |

## Known limits

- No egress filtering yet (see [`../README.md`](../README.md#private-network)).
- No per-box process limit (no `pids` controller on fair-cw) and no disk quota.
- Every sandbox command goes through the one service process.
