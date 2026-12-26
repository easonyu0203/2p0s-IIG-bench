# nashbench

nashbench is a benchmark for algorithms that learn Nash equilibria in
two-player zero-sum games. Most have imperfect information; Tic-Tac-Toe, and
Hex, Connect Three, and Othello on small boards, have perfect information. It
provides games and configurations for which **exact exploitability** remains
feasible.

-   **Games in JAX**, which run under `jax.jit` and `jax.vmap`. Their rules,
    actions, and observations match
    [OpenSpiel](https://github.com/google-deepmind/open_spiel).
-   **One policy interface**: a function from an observation and its legal
    actions to action probabilities, which plays both seats.
-   **Exact exploitability** of that policy, even for games with 10^10
    histories. It also evaluates a policy per seat, and populations of policies.

nashbench includes games with 30 to more than 14 billion terminal histories;
see their
[sizes](https://github.com/easonyu0203/2p0s-IIG-bench/blob/main/docs/benchmarks.md).

## Install

```sh
uv add nashbench  # Or: pip install nashbench
```

## Quickstart

```python
import jax
import jax.numpy as jnp
import nashbench

game = nashbench.make("leduc_poker")

# A policy maps one player's observation to action probabilities.
params = jax.random.normal(
    jax.random.key(0), (*game.observation_shape, game.num_actions)
)


def policy(observation, legal_action_mask):
    logits = observation @ params  # Your network goes here.
    return jax.nn.softmax(jnp.where(legal_action_mask, logits, -jnp.inf))


# Play one game. The same policy acts for both players.
key = jax.random.key(1)
state, timestep = game.reset(key)
while not timestep.done:
    key, subkey = jax.random.split(key)
    probs = policy(timestep.observation, timestep.legal_action_mask)
    action = jax.random.categorical(subkey, jnp.log(probs))
    state, timestep = game.step(state, action)
print(timestep.reward)  # [2]: sums to zero.

# Compute the policy's exact exploitability: 0 at a Nash equilibrium.
print(nashbench.exploitability(game, policy))
```

Before you train, read [Core concepts](https://github.com/easonyu0203/2p0s-IIG-bench/blob/main/docs/core-concepts.md). It explains
players, seats, observations, rewards, and how to play many games in
parallel.

## Documentation

-   [Core concepts](https://github.com/easonyu0203/2p0s-IIG-bench/blob/main/docs/core-concepts.md): players, seats, the step API,
    observations, and rewards.
-   [Evaluation](https://github.com/easonyu0203/2p0s-IIG-bench/blob/main/docs/evaluation.md): the policy interface, mixtures,
    and how exploitability is computed.
-   [Games](https://github.com/easonyu0203/2p0s-IIG-bench/blob/main/docs/games/index.md): the rules, actions, and observation
    layout of each game.
-   [Game sizes](https://github.com/easonyu0203/2p0s-IIG-bench/blob/main/docs/benchmarks.md): information sets and terminal histories
    of each game.
-   [API reference](https://github.com/easonyu0203/2p0s-IIG-bench/blob/main/docs/api-reference.md): every name that `nashbench` exports
    and the source containing its docstring.
-   [Contributing](https://github.com/easonyu0203/2p0s-IIG-bench/blob/main/CONTRIBUTING.md): set up, check, and add a game.

## License

Apache 2.0. See [LICENSE](https://github.com/easonyu0203/2p0s-IIG-bench/blob/main/LICENSE).
