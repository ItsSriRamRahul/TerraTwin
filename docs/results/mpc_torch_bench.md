# Torch MPC vs NumPy MPC (Phase 3, C7 / F6)

Produced by `scripts/bench_mpc.py --farms 64 256 1024 --days 3` on the Mac (Apple M2, 8 GB). Seconds per replan call (all farms, one day), mean over 3 days after one warm-up day. Test-period farms, forecast noise 1.0.

| farms | NumPy CPU | torch MPS | torch CPU | speed-up (best torch vs NumPy) |
|---:|---:|---:|---:|---:|
| 64 | 0.358 | 0.181 | 0.189 | 2.0× |
| 256 | 1.545 | 0.180 | 0.668 | 8.6× |
| 1024 | not run (about 6 s est.) | 0.977 | 3.528 | ~6× est. |

## Correctness

`tests/test_mpc_torch.py` (7 tests, all pass):

- forecast, power and horizon inputs match the NumPy planner on identical states;
- plan costs match the NumPy cost on identical plans to about 1e-7 relative (largest cost about 13,000 ₹);
- the search returns only durations the pump and power limits allow.

Season-level results are **not** yet compared: the two planners use different random generators, so their plans differ draw for draw. Checking that they reach the same return on the same farms is still open.

## Reading the numbers

- On MPS the time is almost flat from 64 to 256 farms (0.18 s), so the cost is per-kernel launch overhead, not arithmetic. Each replan issues about 2,000 small kernels.
- The target (≥10× at equal results, F6) is **not met on this machine**. The target GPU is the RTX 5070 Ti, where launch overhead is much lower, so the speed-up there is expected to be larger. That is unmeasured.
- Next steps to test on the GPU box: time the same script on `cuda`; if launch-bound, try `torch.compile` on `_cost` or fusing the per-day loop.
