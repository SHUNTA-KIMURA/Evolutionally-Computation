"""Serial strategy adapter, preserving the frozen baseline source and fingerprints.

Only use within one runner process, with no concurrent run() calls. Configuration
records the search source hash, so injected searches cannot share checkpoints.
"""
from contextlib import contextmanager
from functools import partial
from . import evolution

@contextmanager
def local_search_strategy(search):
    original=evolution.assess
    evolution.assess=partial(original,search=search)
    try: yield
    finally: evolution.assess=original
