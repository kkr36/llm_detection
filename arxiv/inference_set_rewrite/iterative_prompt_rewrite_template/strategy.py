"""Rewrite strategy for the iterative prompt-rewrite template.

The coding agent overwrites the strategy function each iteration. The only two
things that change are:
  1. The function definition (rewrite_strategy)
  2. The CURRENT_STRATEGY pointer and CURRENT_TIMESTEP increment at the bottom

Real implementation lives in strategy_private.py (kept local, not on GitHub).
"""
from util import split_into_sentences  # noqa: F401


def rewrite_strategy(prompt_model, abstract, model_name):
    raise NotImplementedError


try:
    from strategy_private import *
except ImportError:
    pass

CURRENT_STRATEGY = rewrite_strategy
CURRENT_TIMESTEP = 1
