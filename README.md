# rlcore

Reinforcement learning research primitives for single-agent PPO, IPPO, and
MAPPO. Phase 0 provides global seeding and time-major generalized advantage
estimation (GAE).

## Install and test

The checked profile is Linux ARM64 on CPU, with Python 3.10.19 and uv 0.13.9.

```sh
uv sync --locked
uv run --locked pytest -q
uv build --wheel
```

The uv lock selects the PyTorch 2.9.1 CPU build for this profile. NumPy and
PyTorch are the runtime dependencies. PyTorch's wheel requires NetworkX
transitively. RLCore declares and imports no environment or graph libraries.

## API

- `rlcore.seed.set_global_seeds(seed)` seeds the global Python, NumPy, and
  PyTorch random number generators. Seed environment and independent
  generators in the consumer.
- `rlcore.gae.generalized_advantage_estimate(..., gamma=..., gae_lambda=...)`
  returns `(advantages, returns)` for explicit time-major transitions.
  See the [GAE contract](docs/gae-contract.md) for shapes and boundary cases.

See [source provenance](PROVENANCE.md), [Phase 0 verification](docs/phase0-verification.md),
and the [research milestones](docs/research-milestones.md).
