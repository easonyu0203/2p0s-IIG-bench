# Othello 4x4

`nashbench.make("othello4")` has the rules of OpenSpiel's
[`othello`](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/othello/othello.h)
on a 4x4 board.

> [!NOTE]
> OpenSpiel only has the 8x8 board, whose game tree is far too large for exact
> exploitability. The rules don't depend on the size: the tests compare
> `nashbench.make("othello4", size=8)` with OpenSpiel.

Seats take turns placing a stone on an empty cell so that it captures: in at
least one of the eight directions, a line of the opponent's stones must lie
between the new stone and another stone of the seat. All stones in such lines
change color. A seat that can't capture must pass, and the game ends when
neither seat can. The seat with more stones wins. Seat 0 (black) moves first.
At an equilibrium, seat 1 wins. The game has perfect information.

The board starts with x for seat 0 and o for seat 1:

```text
. . . .
. o x .
. x o .
. . . .
```

## Actions

Actions 0–15 place a stone on that cell. Cells are numbered row by row from the
top left. Action 16 passes, and is legal only if no other action is.

## Observation

242 dimensions:

| Dimensions | Meaning |
| --- | --- |
| 0–1 | Seat, one-hot. |
| 2–17 | Empty cells. |
| 18–33 | The seat's own stones. |
| 34–49 | The opponent's stones. |
| 50–241 | Both seats' moves in order, without passes: 12 slots, each one-hot over the 16 cells. Unused slots are zeros. |

Dimensions 2–49 are laid out like OpenSpiel's observation tensor, which, unlike
those of the other games, depends on the observer. nashbench appends the moves,
so that observations identify information states. Passes are left out because
they are forced, so the moves and the seat imply them. The board is all a
policy needs; to leave out the moves, pass `board_only=True`, as in
[Tic-Tac-Toe](tic-tac-toe.md#policies-of-the-board).

## Rewards

1 for a win, −1 for a loss, and 0 for a draw.
