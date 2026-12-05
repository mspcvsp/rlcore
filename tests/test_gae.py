import pytest
import torch

from rlcore.gae import generalized_advantage_estimate


def case(rewards, values, successor_values, *, terminated=None, truncated=None, valid=None):
    rewards = torch.tensor(rewards, dtype=torch.float64)
    return {
        "rewards": rewards,
        "values": torch.tensor(values, dtype=rewards.dtype),
        "successor_values": torch.tensor(successor_values, dtype=rewards.dtype),
        "terminated": torch.zeros_like(rewards, dtype=torch.bool)
        if terminated is None else torch.tensor(terminated, dtype=torch.bool),
        "truncated": torch.zeros_like(rewards, dtype=torch.bool)
        if truncated is None else torch.tensor(truncated, dtype=torch.bool),
        "valid": torch.ones_like(rewards, dtype=torch.bool)
        if valid is None else torch.tensor(valid, dtype=torch.bool),
    }


def assert_targets(result, advantages, returns):
    for actual, expected in zip(result, (advantages, returns), strict=True):
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=actual.dtype), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("gae_lambda", "advantages", "returns"),
    [
        (0.0, [0.5, 1.0, 1.5], [2.5, 4.0, 5.5]),
        (0.5, [0.84375, 1.375, 1.5], [2.84375, 4.375, 5.5]),
        (1.0, [1.375, 1.75, 1.5], [3.375, 4.75, 5.5]),
    ],
)
def test_ordinary_transitions_and_live_rollout_cut(gae_lambda, advantages, returns):
    inputs = case([1, 2, 3], [2, 3, 4], [3, 4, 5])
    result = generalized_advantage_estimate(**inputs, gamma=0.5, gae_lambda=gae_lambda)
    assert_targets(result, advantages, returns)


@pytest.mark.parametrize("also_truncated", [False, True])
def test_terminal_decision_is_valid_and_takes_precedence(also_truncated):
    inputs = case(
        [7, 50],
        [2, 0],
        [float("nan"), 0],
        terminated=[True, False],
        truncated=[also_truncated, False],
    )
    result = generalized_advantage_estimate(**inputs, gamma=0.9, gae_lambda=0.8)
    assert_targets(result, [5, 50], [7, 50])


@pytest.mark.parametrize(("next_episode_reward", "next_advantage"), [(150, 50), (50, -50)])
def test_retired_ppo_truncation_regression(next_episode_reward, next_advantage):
    # The ending observation is valued at 10. The next row is a reset valued at 100.
    inputs = case(
        [1, next_episode_reward],
        [2, 100],
        [10, float("nan")],
        terminated=[False, True],
        truncated=[True, False],
    )
    result = generalized_advantage_estimate(**inputs, gamma=0.9, gae_lambda=0.8)
    assert_targets(result, [8, next_advantage], [10, next_episode_reward])


def test_padding_and_invalid_gaps_cut_trace_and_ignore_placeholders():
    nan = float("nan")
    inputs = case(
        [1, nan, 50, nan],
        [2, nan, 0, nan],
        [10, nan, nan, nan],
        terminated=[False, False, True, False],
        valid=[True, False, True, False],
    )
    result = generalized_advantage_estimate(**inputs, gamma=0.5, gae_lambda=1.0)
    assert_targets(result, [4, 0, 50, 0], [6, 0, 50, 0])


def test_asynchronous_environment_and_agent_streams_are_independent():
    inputs = case(
        [[[1, 10], [100, 1000]], [[2, 20], [200, 2000]], [[3, 30], [300, 3000]]],
        [[[0, 0], [0, 0]]] * 3,
        [[[0, 0], [0, 8]], [[0, 4], [0, 0]], [[0, 0], [0, 0]]],
        terminated=[
            [[False, False], [True, False]],
            [[True, False], [False, True]],
            [[False, False], [False, False]],
        ],
        truncated=[
            [[False, False], [False, True]],
            [[False, True], [False, False]],
            [[False, False], [False, False]],
        ],
    )
    expected = [[[2, 21], [100, 1004]], [[2, 22], [350, 2000]], [[3, 30], [300, 3000]]]
    result = generalized_advantage_estimate(**inputs, gamma=0.5, gae_lambda=1.0)
    assert_targets(result, expected, expected)


def test_single_step_preserves_dtype_device_shape_and_inputs_without_autograd():
    inputs = case([[3, 9]], [[2, 4]], [[6, 8]])
    for key in ("rewards", "values", "successor_values"):
        inputs[key] = inputs[key].float().requires_grad_()
    original = {key: tensor.detach().clone() for key, tensor in inputs.items()}

    result = generalized_advantage_estimate(**inputs, gamma=0.5, gae_lambda=0.8)

    assert_targets(result, [[4, 9]], [[6, 13]])
    for tensor in result:
        assert tensor.dtype == torch.float32
        assert tensor.device == inputs["rewards"].device
        assert tensor.shape == (1, 2)
        assert not tensor.requires_grad
    for name, tensor in inputs.items():
        torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)


@pytest.mark.parametrize("key", ["values", "successor_values", "terminated", "truncated", "valid"])
def test_rejects_mismatched_shapes_without_broadcasting(key):
    inputs = case([[1, 2]], [[0, 0]], [[0, 0]])
    inputs[key] = inputs[key][0]
    with pytest.raises(ValueError, match=rf"{key}.*shape"):
        generalized_advantage_estimate(**inputs, gamma=0.9, gae_lambda=0.8)


@pytest.mark.parametrize("rewards", [[], 1])
def test_requires_nonempty_time_axis(rewards):
    inputs = case(rewards, rewards, rewards)
    with pytest.raises(ValueError, match="nonempty leading time axis"):
        generalized_advantage_estimate(**inputs, gamma=0.9, gae_lambda=0.8)


@pytest.mark.parametrize("truncated", [False, True])
def test_rejects_missing_required_successor_value(truncated):
    inputs = case([1], [2], [float("nan")], truncated=[truncated])
    with pytest.raises(ValueError, match="finite actual successor"):
        generalized_advantage_estimate(**inputs, gamma=0.9, gae_lambda=0.8)


@pytest.mark.parametrize("key", ["rewards", "values"])
def test_rejects_nonfinite_values_on_valid_transitions(key):
    inputs = case([1], [2], [0], terminated=[True])
    inputs[key][0] = float("inf")
    with pytest.raises(ValueError, match="finite rewards and current values"):
        generalized_advantage_estimate(**inputs, gamma=0.9, gae_lambda=0.8)


@pytest.mark.parametrize(
    ("key", "dtype", "error"),
    [("values", torch.float32, "share a float32 or float64"),
     ("valid", torch.int64, "boolean dtype")],
)
def test_rejects_invalid_dtypes(key, dtype, error):
    inputs = case([1], [2], [3])
    inputs[key] = inputs[key].to(dtype)
    with pytest.raises(ValueError, match=error):
        generalized_advantage_estimate(**inputs, gamma=0.9, gae_lambda=0.8)


@pytest.mark.parametrize(("gamma", "gae_lambda"), [(-0.1, 0.8), (0.9, 1.1), (float("nan"), 0.8)])
def test_rejects_invalid_hyperparameters(gamma, gae_lambda):
    inputs = case([1], [2], [3])
    with pytest.raises(ValueError, match="must be in"):
        generalized_advantage_estimate(**inputs, gamma=gamma, gae_lambda=gae_lambda)
