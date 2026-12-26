# Connect Three

`nashbench.make("connect_three")` replicates OpenSpiel's
[`connect_four`](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/connect_four/connect_four.h)
on a 4x4 board, where three stones in a line win.

Seats take turns dropping a stone into a column, where it falls on top of the
stones below. Seat 0 plays x and moves first. The first seat with three stones
in a row, column, or diagonal wins, and a full board without a line is a draw.
At an equilibrium, seat 0 wins. The game has perfect information.

## Actions

Action `i` drops a stone into column `i`, from 0 at the left to 3 at the right.
A column is legal if it isn't full.

## Observation

114 dimensions. Cells are numbered row by row from the bottom, so cell 0 is at
the bottom left:

| Dimensions | Meaning |
| --- | --- |
| 0–1 | Seat, one-hot. |
| 2–17 | Cells with x, the stones of seat 0. |
| 18–33 | Cells with o, the stones of seat 1. |
| 34–49 | Empty cells. |
| 50–113 | Both seats' moves in order: 16 slots, each one-hot over the four columns. Unused slots are zeros. |

Dimensions 2–49 are OpenSpiel's observation tensor. nashbench appends the
moves, so that observations identify information states. The board is all a
policy needs; to leave out the moves, pass `board_only=True`, as in
[Tic-Tac-Toe](tic-tac-toe.md#policies-of-the-board).

## Rewards

1 for a win, −1 for a loss, and 0 for a draw.
