# Mac device benchmark: CPU vs Apple MPS (2026-12-14)

**Machine:** MacBook Air, Apple M2, 8 GB unified memory, macOS 14.2.1.
**Software:** torch 2.5.1 (see "Why torch 2.5.1" below), numpy 2.2, Python 3.12.

## 1. Env + policy throughput (no PPO update)

`scratch` benchmark: one GPU-twin step plus one forward pass of the MLP policy per iteration, 40 iterations after warm-up, `pool_size=2000`.

| batch (envs) | CPU env-steps/s | MPS env-steps/s |
|---:|---:|---:|
| 1,024 | 67,760 | 37,752 |
| 4,096 | 68,316 | 113,818 |
| 16,384 | 63,587 | 137,341 |

**Reading:** MPS only pays off from about 4k envs. Below that, per-kernel launch overhead dominates and the CPU is faster.

## 2. Full PPO training (scripts/train.py, `configs/train/ppo_v1_mps.yaml`)

| run | envs × steps | minibatches | device | throughput | result |
|---|---|---:|---|---:|---|
| smoke A | 1,024 × 32 | 4 | MPS | ~4.5k steps/s | completed |
| smoke B | 1,024 × 32 | 4 | CPU | ~8.8k steps/s (stage 2) | completed |
| smoke C | 4,096 × 32 | 2 | MPS | — | **out of memory** (MPS allocated 5.8 GB, limit 9.1 GB) |
| smoke D | 4,096 × 32 | 8 | MPS | ~4.6k steps/s | completed, 5.5 M steps (scale 0.02), no errors |

**Reading:** the simulator is not the bottleneck during training. At 4,096 envs the env alone runs at ~114k steps/s, so one 131k-transition rollout takes ~1 s. Full PPO runs at ~4.6k steps/s, i.e. ~28 s per update. The gap is the gradient step.

Gradient-step micro-benchmark (`upd_bench.py`, 16,384-sample minibatch, same network):

| device | ms per grad step | estimated update (4 epochs × 8 minibatches) |
|---|---:|---:|
| CPU | 371 | ~12 s |
| MPS | 583 | ~19 s |

So on this M2 the **update is slower on MPS than on CPU**, even though the env is faster on MPS at 4k+ envs. A hybrid (env on MPS, learner on CPU) would be ~13 s per update, about 10k steps/s; not yet built.

## 3. Memory

- Env state is small: about 0.15 GB at 4,096 envs with a 4,000-farm pool (`mem_probe`).
- Memory is dominated by the **update's activations**. With 2 minibatches (64k samples each) the update ran out of MPS memory on an 8 GB Mac. Eight minibatches (16k each) fixed it at the same batch size.
- Mac settings: `num_envs: 4096`, `pool_size: 4000`, `num_minibatches: 8`.

## 4. Why torch 2.5.1

With torch 2.15.0 (the latest in the venv at the time), `nn.Linear` on MPS aborts the process with an `NSException` (`_mps_linear_nograd`, `MPSNDArray initWithBuffer`) on this macOS 14.2 machine. Even a bare 2-D `nn.Linear` crashes, while basic ops (add, 4×4 matmul, categorical sampling, gather) work. torch 2.5.1 runs the same kernels correctly.

Pin for macOS 14 + MPS: `torch==2.5.1` (`pip install "torch==2.5.1"`). Re-test newer torch before upgrading.

## 5. Bugs found and fixed while doing this

- **Torch env state aliased NumPy arrays on CPU.** `torch.as_tensor` shares memory with a NumPy array when the dtype already matches. In `load_state_from`, the torch env then saw the NumPy reference env's state change when that env stepped, so the hours and parity tests failed on CPU (`tests/test_torch_env.py`). The fix is `torch.tensor(...)` (always copies). The four parity failures from Phase 2 are fixed; the test suite is 50/50.
- **Float64 in `RewardScaler`** would crash on MPS (no float64 support). It now uses float32 on MPS.
- **Silent CPU fallback** in `train()`: an unavailable CUDA device quietly trained on CPU. `terratwin/device.py` now raises if a requested device is missing.

## 6. Recommendation

- **Development and tests on the Mac:** CPU or MPS, both pass the suite.
- **Smoke training on the Mac:** `configs/train/ppo_v1_mps.yaml`. `--device auto` currently picks MPS, which is the slower choice for the update on this machine; use `--device cpu` for smoke runs unless you are testing MPS itself. Use `--scale` to shorten.
- **Next Mac step (if worth it):** split the env (MPS) from the learner (CPU). Only worth building if Mac training is needed at all; the CUDA machines remain the place for real runs.
- **Full training:** CUDA (the RTX 5070 Ti or the A100). The Mac MPS path does not reach the CUDA throughput (about 180k steps/s implied by the 260 M steps in ~24 min in `docs/results/2026-11-04-ppo-v1.md`), so plan a Mac run as a sanity check, not a result.
