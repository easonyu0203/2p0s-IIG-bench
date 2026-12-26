"""Othello, as in OpenSpiel's `othello`, on a board of any even size."""

import dataclasses
from typing import override

import jax
import jax.numpy as jnp
import numpy as np

from nashbench import core
from nashbench.games import _board


@core.pytree_dataclass
class OthelloState(_board.BoardState):
    """State of Othello.

    Attributes:
        board: `[num_cells]` int32 seat owning each cell, or -1 if empty.
        history: `[num_cells - 4]` int32 cells played so far by both seats,
            then -1s. Passes are left out: they are forced, so the cells
            imply them.
    """

    board: jax.Array
    history: jax.Array


class Othello(_board.BoardGame[OthelloState]):
    """Othello, a game of perfect information. Seat 0 (black) moves first.

    A seat that can't capture must pass, which is the last action.
    """

    def __init__(self, size: int = 4, board_only: bool = False):
        """Creates the game.

        Args:
            size: The board has `size` x `size` cells.
            board_only: Whether observations leave out the order of moves.
        """
        super().__init__(size**2, size**2 - 4, size**2, board_only)
        self.size = size
        self.num_cells = size**2
        self.num_actions = self.num_cells + 1
        # `[num_cells + 1, 8, size - 1]` cells passed when leaving a cell in
        # each direction, padded with `num_cells`. The last row is for passes.
        self._rays = np.full((self.num_actions, 8, size - 1), self.num_cells)
        steps = [d for d in np.ndindex(3, 3) if d != (1, 1)]
        for r, c, k, i in np.ndindex(size, size, 8, size - 1):
            y = r + (i + 1) * (steps[k][0] - 1)
            x = c + (i + 1) * (steps[k][1] - 1)
            if 0 <= y < size and 0 <= x < size:
                self._rays[size * r + c, k, i] = size * y + x

    @override
    def initial_states(self):
        # No chance events: a single initial state.
        board = np.full((1, self.num_cells), -1, np.int32)
        corner = (self.size // 2 - 1) * (self.size + 1)
        board[0, [corner, corner + self.size + 1]] = 1
        board[0, [corner + 1, corner + self.size]] = 0
        states = OthelloState(
            current_seat=jnp.zeros(1, jnp.int32),
            done=jnp.zeros(1, bool),
            board=jnp.asarray(board),
            history=jnp.full((1, self.num_cells - 4), -1, jnp.int32),
        )
        return states, np.ones(1)

    @override
    def apply_action(self, state, action):
        seat = state.current_seat
        cells = jnp.arange(self.num_cells)
        captured = self._captures(state.board, seat)[action]
        flipped = jnp.asarray(self._rays)[action] == cells[:, None, None]
        flipped = (flipped & captured).any((1, 2))
        board = jnp.where(flipped | (cells == action), seat, state.board)
        turn = (state.history >= 0).sum()
        is_slot = jnp.arange(state.history.size) == turn
        is_move = action < self.num_cells
        return dataclasses.replace(
            state,
            current_seat=1 - seat,
            done=~(self._can_play(board, 0) | self._can_play(board, 1)).any(),
            board=board,
            history=jnp.where(is_slot & is_move, action, state.history),
        )

    @override
    def _cell_state(self, state, seat):
        # 0 empty, 1 own, 2 the opponent's.
        cell_state = jnp.where(state.board == seat, 1, 2)
        return jnp.where(state.board < 0, 0, cell_state)

    @override
    def legal_action_mask(self, state, seat):
        can_play = self._can_play(state.board, seat)
        return jnp.append(can_play, ~can_play.any())

    @override
    def returns(self, state):
        lead = (state.board == 0).sum() - (state.board == 1).sum()
        win = jnp.where(state.done, jnp.sign(lead), 0).astype(jnp.float32)
        return jnp.stack([win, -win])

    def _can_play(self, board, seat):
        """Returns the `[num_cells]` mask of cells where `seat` can play."""
        captures = self._captures(board, seat)[:-1]
        return (board < 0) & captures.any((1, 2))

    def _captures(self, board, seat):
        """Returns which cells of each ray `seat` captures by playing there."""
        ray = jnp.append(board, -1)[self._rays]
        # The opponent's stones next to the cell, if one of `seat` ends them.
        run = jnp.cumprod(ray == 1 - seat, -1).astype(bool)
        end = jnp.arange(self.size - 1) == run.sum(-1, keepdims=True)
        return run & (end & (ray == seat)).any(-1, keepdims=True)
