# Hex 3

`nashbench.make("hex3")` replicates OpenSpiel's
[`hex`](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/hex/hex.h)
on a 3x3 board, without the swap rule.

Seats take turns placing a stone on an empty cell of a rhombus of hexagonal
cells. Seat 0 (black) moves first and wins by connecting the top and bottom
rows with its stones; seat 1 (white) wins by connecting the left and right
columns. There are no draws. At an equilibrium, seat 0 wins.

Hex has perfect information. It's the perfect information counterpart of
[Dark Hex 3](dark-hex.md), with the same board and actions.

## Actions

Action `i` places a stone on cell `i`. Cells are numbered row by row, and each
row is shifted half a cell to the right of the row above it:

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
| 2–10 | Black stones, of seat 0. |
| 11–19 | White stones, of seat 1. |
| 20–28 | Empty cells. |
| 29–109 | Both seats' moves in order: nine slots, each one-hot over the nine cells. Unused slots are zeros. |

Dimensions 2–28 are OpenSpiel's observation tensor with
`plain_obs_tensor=true`. nashbench appends the moves, so that observations
identify information states. The board is all a policy needs; to leave out the
moves, pass `board_only=True`, as in
[Tic-Tac-Toe](tic-tac-toe.md#policies-of-the-board).

## Rewards

1 for a win and −1 for a loss.
