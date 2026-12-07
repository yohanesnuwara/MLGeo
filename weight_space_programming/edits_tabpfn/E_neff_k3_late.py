"""Effective-sample-size edit with K = 3 on ICL layers range(12, 24) (see neff_common.py)."""
import importlib.util
import os

_s = importlib.util.spec_from_file_location("neff_common", os.path.join(os.path.dirname(__file__), "neff_common.py"))
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)


def edit(get, set, acts):
    _m.neff_edit(get, set, K=3, layers=range(12, 24))
