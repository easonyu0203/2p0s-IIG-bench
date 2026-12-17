# Tic-Tac-Toe

`nashbench.make("tic_tac_toe")` replicates OpenSpiel's
[`tic_tac_toe`](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/tic_tac_toe/tic_tac_toe.h).

Seats take turns marking an empty cell of a 3x3 board. Seat 0 plays x and
moves first. The first seat with three marks in a line wins, and a full board
without a line is a draw. At an equilibrium, the game is a draw.

Unlike the other games, Tic-Tac-Toe has perfect information. It's the perfect
information counterpart of [Phantom Tic-Tac-Toe](phantom-tic-tac-toe.md), with
the same actions and observation size.

## Actions

Action `i` marks cell `i`. Cells are numbered row by row:

```text
0 1 2
3 4 5
6 7 8
```

A cell is legal if it's empty.

## Observation

110 dimensions:

| Dimensions | Meaning |
| --- | --- |
| 0–1 | Seat, one-hot. |
| 2–10 | Empty cells. |
| 11–19 | Cells with o, the mark of seat 1. |
| 20–28 | Cells with x, the mark of seat 0. |
| 29–109 | Both seats' moves in order: nine slots, each one-hot over the nine cells. Unused slots are zeros. |

> [!NOTE]
> OpenSpiel's `tic_tac_toe` has no information-state tensor. Dimensions 2–28
> are its observation tensor, the board. nashbench appends the moves, so that
> observations identify information states, like OpenSpiel's
> information-state strings.

### Policies of the board

The board is all a policy needs: how it came about doesn't affect the rest of
the game. The moves are there because [exact
exploitability](../evaluation.md#how-its-computed) is computed over
information states with perfect recall, and because a policy may depend on
them.

To train a policy that ignores the moves, drop them in the policy:

```python
def policy(observation, legal_action_mask):
    logits = network.apply(params, observation[:29])  # Seat and board.
    return jax.nn.softmax(jnp.where(legal_action_mask, logits, -jnp.inf))
```

Its exploitability is exact, and is the same as in the game without the moves:
against a policy of the board, a best response gains nothing from remembering
them.

## Rewards

1 for a win, −1 for a loss, and 0 for a draw.
