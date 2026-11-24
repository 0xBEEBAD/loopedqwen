# Looped Qwen3.8-27B on MLX

Local experiment comparing stock Qwen with repeated passes through the model's middle layers. The project contains the loop wrapper and training code, a Python `mlx-lm` inference endpoint, evaluators, and selected benchmark evidence. It is not a native `mlx-serve` integration or an official gBench submission.

- [Handoff and reproduction runbook](HANDOFF.md)
- [Full results and protocol history](runs/RESULTS.md)
- [Gate 4 adapter download](https://github.com/jasontitus/loopedqwen/releases/tag/gate4-cotret-300) (private; stock weights are not bundled)
