"""Effective-sample-size edit with K = 10: every ICL layer attends as if the context had n/10 rows.
See neff_common.py for the mechanism."""
import importlib.util
import os

_s = importlib.util.spec_from_file_location("neff_common", os.path.join(os.path.dirname(__file__), "neff_common.py"))
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)


def edit(get, set, acts):
    _m.neff_edit(get, set, K=10)
