# GPU options for the MACE fine-tune — Alex, 2026-11-29

Fine-tune job: MACE-MP-0 small, naive fine-tuning, cleaned data train 470 / val 59 / test 54, cells 96–264 atoms, batch 2, float64. Full run estimated ~1–3 h on an A100/H100-class GPU, 75–115 h on this CPU-only VM. Config at ~/workspace/mace-test/finetune/finetune.yaml.

## HPC

### Isambard-AI (Bristol) — best HPC option, if you have AIRR access
- Phase 1: 42 nodes, 168 GH200. Phase 2: 1,320 nodes, 5,280 GH200.
- Each node: 4× GH200 superchips, each = Grace CPU (72 cores) + H100 GPU with 96 GB HBM3, 120 GB LPDDR5. Per node: 288 CPU cores, 384 GB GPU memory, 460 GB usable CPU memory, Slingshot 11.
- Caveat: Arm (aarch64). x86_64 conda environments will NOT work — need aarch64 builds or containers. MACE/PyTorch have aarch64 wheels, but test the install on one GH200 first; cuequivariance CUDA acceleration may not be available, MACE falls back without it.
- Note: Isambard-AI is a separate system from Isambard 3, with separate (DSIT/UKRI AIRR) access.

### Isambard 3 (Bristol, GW4) — CPU main system, small GPU comparison system
- Isambard 3 Grace itself is CPU-only: 384 nodes, each 2× 72-core Grace CPUs, 240 GB. No GPUs — do NOT plan the fine-tune there.
- Its MACS (Multi-Architecture Comparison System, x86-64) does have GPUs, but only 1–2 nodes per type:
  - `hopper`: 1 node, 4× NVIDIA H100 PCIe 80 GB, 1× 32-core AMD EPYC 7543P, 256 GB.
  - `ampere`: 2 nodes, 4× NVIDIA A100 SXM4 40 GB each, 1× 32-core EPYC 7543P, 256 GB.
  - `instinct`: 2 nodes, 4× AMD MI100 32 GB (ROCm, not CUDA).
- The single H100 node would do the job well and is x86, so the standard environment works. But it is a small shared comparison resource — check queue/allocation.

### Exeter ISCA — check what the gpu partition actually offers today
- Historically GPU nodes were Tesla K80s — those are Kepler (compute 3.7) and CANNOT run modern PyTorch/MACE, so ignore them.
- A departmental note says Isca has had 32 A100 cards installed, and Exeter Research IT says GPU capabilities are being progressively introduced throughout 2026, with a Slurm `gpu` partition (`--gres=gpu:1`, CUDA 12.1.1 in the GPU training course). That is promising but not confirmed from the docs alone.
- Action: check with the ISCA team / `sinfo -p gpu` and `nvidia-smi` on a gpu node before planning around it. If A100s are live, ISCA is the most convenient HPC option (local, x86).

### ARCHER2 — do not use for this
- Main system is CPU-only: 5,860 nodes, 2× AMD EPYC 7742 64-core. No NVIDIA GPUs.
- Its GPU Development Platform is only 4 nodes, each 4× AMD Instinct MI210 (64 GB HBM2e, CDNA2), 1× 32-core EPYC, 512 GB. It is for development/testing, NOT production; max 12 h walltime, 1–2 nodes/job, shared/exclusive QoS.
- MI210 is AMD ROCm, not CUDA — MACE would need a ROCm PyTorch build and would lose CUDA acceleration. Not worth it for this job.
- Also note: the ARCHER2 docs say the full system was available 22 Nov 2021 until 20 Nov 2026 — check the current service status before assuming access.

## Alex's own machines (x86, standard CUDA PyTorch — easiest to actually run)

| Machine | GPU | VRAM | CUDA cores | Verdict |
|---|---|---|---|---|
| Home | RTX 3090 | 24 GB GDDR6X | 10,496 | Best own-machine option. Plenty of VRAM for batch 2 float64 on 264-atom cells. No queue, no allocation. Recommended if you want it done today. |
| Laptop | RTX 3080 Ti (mobile) | 16 GB GDDR6 | 7,424 | Good second choice. 16 GB should fit batch 2 float64, or batch 1 to be safe. Watch thermals/noise on a long run. |
| Workstation | RTX A1000 | 8 GB GDDR6 | 2,304 | Weakest. 8 GB VRAM is tight for float64 batch 2 on large cells — use float32 and/or batch 1, or keep it for smoke tests. |

## Recommendation

1. Fastest path to a result: home RTX 3090 — copy `~/workspace/mace-test/finetune/` and `dataset_clean/` over, run `run_finetune_full.sh` with `--device=cuda`, ~1–3 h.
2. Best HPC path: Isambard-AI GH200 (one GH200, 96 GB), if your AIRR access covers it — but budget time to build the aarch64 environment first.
3. Next HPC: Isambard 3 MACS `hopper` (single H100 node) or ISCA if its A100s are live — check both before committing.
4. Avoid: Isambard 3 Grace (no GPU), ARCHER2 (CPU-only main system; MI210 dev platform is ROCm and dev-only), ISCA K80s (too old for PyTorch).

Sources: https://docs.isambard.ac.uk/specs/, https://docs.archer2.ac.uk/user-guide/gpu/, https://www.exeter.ac.uk/departments/it/research-it/compute/
