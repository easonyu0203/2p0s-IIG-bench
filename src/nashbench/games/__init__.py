"""The benchmark games, by name."""

from collections.abc import Callable
import functools

from nashbench import core
from nashbench.games import battleship
from nashbench.games import blotto
from nashbench.games import connect_three
from nashbench.games import dark_hex
from nashbench.games import goofspiel
from nashbench.games import hex
from nashbench.games import kuhn_poker
from nashbench.games import leduc_poker
from nashbench.games import liars_dice
from nashbench.games import oshi_zumo
from nashbench.games import othello
from nashbench.games import phantom_ttt
from nashbench.games import tic_tac_toe
from nashbench.games import universal_poker

#: Constructor of each game, by name.
REGISTRY: dict[str, Callable[..., core.Game]] = {
    "kuhn_poker": kuhn_poker.KuhnPoker,
    "leduc_poker": leduc_poker.LeducPoker,
    "tic_tac_toe": tic_tac_toe.TicTacToe,
    "hex3": hex.Hex3,
    "connect_three": connect_three.ConnectThree,
    "othello4": functools.partial(othello.Othello, size=4),
    "phantom_ttt": functools.partial(phantom_ttt.PhantomTTT, abrupt=False),
    "phantom_ttt_abrupt": functools.partial(
        phantom_ttt.PhantomTTT, abrupt=True
    ),
    "dark_hex3": functools.partial(dark_hex.DarkHex3, abrupt=False),
    "dark_hex3_abrupt": functools.partial(dark_hex.DarkHex3, abrupt=True),
    "goofspiel": goofspiel.Goofspiel,
    "liars_dice": liars_dice.LiarsDice,
    "oshi_zumo": oshi_zumo.OshiZumo,
    "battleship": battleship.Battleship,
    "blotto": blotto.Blotto,
    "universal_poker": universal_poker.UniversalPoker,
}


def make(name: str, *, normalize_rewards: bool = False, **kwargs) -> core.Game:
    """Returns the game named `name`, a key of `REGISTRY`.

    Args:
        name: Name of the game.
        normalize_rewards: Whether to divide rewards and exploitability by
            the most a seat can win, so that rewards lie in [-1, 1]. This
            changes only the poker games, whose rewards are chips.
        **kwargs: Game parameters, such as `num_cards` of `"goofspiel"`.
    """
    if name not in REGISTRY:
        raise ValueError(
            f"Unknown game {name!r}; choose from {list(REGISTRY)}."
        )
    game = REGISTRY[name](**kwargs)
    if normalize_rewards:
        game.reward_scale = 1 / game.max_return
    return game
