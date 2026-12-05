# Generalized advantage estimation contract

`rlcore.gae.generalized_advantage_estimate` computes advantages and value
targets for an already collected batch. The caller supplies the current and
actual successor values from the behavior critic. For a recurrent critic, it
must use the context of the stream that produced the transition.

## Tensor inputs and outputs

| Argument | Type and meaning |
|---|---|
| `rewards` | Dense floating-point tensor of rewards earned by the decisions at time `t`. |
| `values` | Critic values at those decisions, in reward units. |
| `successor_values` | Critic values for each transition's actual successor observation, including the final observation before a same-step reset. |
| `terminated` | Boolean true terminal flag. |
| `truncated` | Boolean external truncation flag. |
| `valid` | Boolean decision and transition validity. A valid terminal decision stays valid. |
| `gamma`, `gae_lambda` | Scalar discount factor and trace parameter in `[0, 1]`. |

Every tensor has the same shape `[T, ...]`, with `T > 0`, and is on the same
device. The numeric tensors share a dtype of `torch.float32` or `torch.float64`.
All true elements of `valid` require finite rewards and current values. A
finite successor value is mandatory for every valid nonterminal transition.
Use a placeholder such as NaN for unavailable values and mark a row invalid
only when the transition itself is invalid. An unavailable required bootstrap
raises `ValueError`. The function cannot tell whether a finite numeric value
describes the real successor or a reset observation. The collector owns that
alignment.

Each trailing index identifies an independent stream. Examples are `[T]`,
`[T, environments]`, and `[T, environments, agents]`. Apply GAE before
flattening trajectories for minibatches. Use a separate stream for a team
critic when its targets are defined at environment level.

The result is `(advantages, returns)`. Both tensors preserve shape, device, and
dtype, are detached from autograd, and are zero at invalid rows. The function
does not modify its inputs or normalize rewards, advantages, or targets.

## Recurrence and boundaries

For a valid transition, let `b[t] = not terminated[t]` and
`c[t] = b[t] and not truncated[t]`.

```text
delta[t] = reward[t] + gamma * b[t] * successor_value[t] - value[t]
advantage[t] = delta[t] + gamma * gae_lambda * c[t] * advantage[t + 1]
return[t] = value[t] + advantage[t]
```

The masked terms are selected before arithmetic so an unused NaN successor
cannot affect a true terminal. The recurrence begins with zero advantage
beyond the collection window. An invalid row has zero advantage and return,
and prevents a trace from reaching valid data on the other side of the gap.

| Boundary | Bootstrap | Continue within the collected trace |
|---|---|---|
| Ordinary transition | Actual successor | Yes |
| True termination, including simultaneous truncation | Zero | No |
| External time-limit truncation | Final observation of the ending episode | No |
| Collection cut in a live episode | Live successor | No later sample exists in this batch |
| Invalid or padded row | Zero | No |

Internal episode boundaries must be supplied by the caller. A genuine
finite-horizon task endpoint should be classified using the task's termination
semantics. A batch cut by itself does not indicate an episode reset.

[Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
