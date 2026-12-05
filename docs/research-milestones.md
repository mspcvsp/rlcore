# Research milestones after Phase 0

1. Feed-forward single-agent PPO.
2. Feed-forward IPPO.
3. Feed-forward MAPPO.
4. Recurrent single-agent PPO validation in POPGym.
5. Recurrent IPPO and MAPPO.
6. S5 memory architecture comparison.
7. Overcooked cooperative experiments.

The single-agent PPO and IPPO consumers should exercise a common rollout
contract before it becomes a public API. Keep their runners, policies,
optimization, and adapters in the research consumer. The next phase owns
environment selection and adapter implementation.

## Questions to settle before IPPO

| Contract | Question for the first environment |
|---|---|
| Stepping | Does a step apply joint actions or one agent action? Which agents acted and which transitions are returned? |
| Roster and lifecycle | Is the roster fixed? How are agent IDs, absence, respawns, and policy sharing represented? |
| Observations and actions | What are the per-agent spaces and dtypes? Which agents can be batched without padding? |
| Reward ownership | Are rewards per-agent or team-level? How is a terminal decision credited? |
| Legal actions | Where does the pre-action mask come from? What should happen when an active agent has no legal action? |
| Termination and truncation | Which events end an agent versus the team? Which endpoints are true task terminals? |
| Autoreset | Do resets occur explicitly, in the same call, or on the next call? How are reset-only rows marked? |
| Final observations | Can the adapter recover each actual successor observation before reset, including at a time limit? |
| Centralized critic | What state is available only during training? Is its value team-level or agent-conditioned, and what final state is available for bootstrapping? |

Use the actual adapter to exercise one complete episode and an external time
limit before freezing the transition schema. Keep actor inputs independent of
critic-only information.
