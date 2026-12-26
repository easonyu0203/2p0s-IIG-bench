"""Board games of perfect information."""

import abc
import copy
import dataclasses
import functools
from typing import override

import jax
import jax.numpy as jnp

from nashbench import core
from nashbench import sequence_form


@core.pytree_dataclass
class BoardState(core.GameState):
    """State of a board game.

    Attributes:
        board: `[num_cells]` int32 seat owning each cell, or -1 if empty.
        history: `[num_moves]` int32 moves so far by both seats, then -1s.
    """

    board: jax.Array
    history: jax.Array


class BoardGame[S: BoardState](core.Game[S]):
    """A game whose observation has the board, and the moves in order.

    The seat and the board are all a policy needs. The moves are there since
    exact exploitability needs observations with perfect recall. With
    `board_only`, observations leave the moves out, and exploitability is still
    exact: the game tree is built with the moves, then hides them from the
    policy.
    """

    def __init__(
        self, num_cells: int, num_moves: int, num_choices: int, board_only: bool
    ):
        """Creates the game.

        Args:
            num_cells: Cells of the board.
            num_moves: Most moves of a game.
            num_choices: Choices of a move.
            board_only: Whether observations leave out the moves.
        """
        self.board_only = board_only
        self._num_choices = num_choices
        moves = 0 if board_only else num_moves * num_choices
        self.observation_shape = (2 + 3 * num_cells + moves,)

    @abc.abstractmethod
    def _cell_state(self, state: S, seat: jax.Array) -> jax.Array:
        """Returns the `[num_cells]` int32 states, 0 to 2, of OpenSpiel."""

    @override
    def observe(self, state, seat):
        parts = [
            jax.nn.one_hot(seat, 2),
            jax.nn.one_hot(self._cell_state(state, seat), 3).T.ravel(),
        ]
        if not self.board_only:
            moves = jax.nn.one_hot(state.history, self._num_choices)
            parts.append(moves.ravel())
        return jnp.concatenate(parts)

    @functools.cached_property
    def sequence_form(self) -> sequence_form.SequenceForm:
        """The sequence form, whose information sets remember the moves."""
        if not self.board_only:
            return sequence_form.enumerate_tree(self)
        game = copy.copy(self)
        game.board_only = False
        form = game.sequence_form
        size = self.observation_shape[0]
        return dataclasses.replace(
            form, observe=lambda infosets: form.observe(infosets)[..., :size]
        )
