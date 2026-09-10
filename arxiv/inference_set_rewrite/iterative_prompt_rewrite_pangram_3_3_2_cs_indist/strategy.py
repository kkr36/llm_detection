"""Rewrite strategies for the in-distribution (multillm-'cs.') Pangram-3.3.2 optimization.

The coding agent overwrites the strategy function each iteration. The only two
things that change are:
  1. The function definition (rewrite_function_{t}); do not remove old
     rewrite_function definitions, just add new ones below
  2. The CURRENT_STRATEGY pointer at the bottom
  3. the CURRENT_TIMESTEP increment at the bottom (equivalent to t)

Real implementations live in strategy_private.py (kept local, not on GitHub).
"""
from util import split_into_sentences  # noqa: F401


def rewrite_function_1(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_2(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_3(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_4(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_5(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_6(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_7(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_8(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_9(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_10(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_11(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_12(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_13(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_14(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_15(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_16(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_17(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_18(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_19(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_20(prompt_model, abstract, model_name):
    raise NotImplementedError

def rewrite_function_21(prompt_model, abstract, model_name):
    raise NotImplementedError

try:
    from strategy_private import *
except ImportError:
    pass

CURRENT_STRATEGY = rewrite_function_20
CURRENT_TIMESTEP = 20
