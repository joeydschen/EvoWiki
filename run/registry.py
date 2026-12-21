# -*- coding: utf-8 -*-
"""Registry mapping a method name -> factory that returns a BaseMethod instance.

The runner addresses methods by these names. The implementation lives in
method/EvoWiki/method.py.
"""
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
METHOD_ROOT = os.path.abspath(os.path.join(_THIS, "..", "method"))
sys.path.insert(0, METHOD_ROOT)


def _load(module_subpath):
    """Import method/<module_subpath>/method.py and return its module object."""
    import importlib
    return importlib.import_module(f"{module_subpath}.method")


# name -> (module_subpath, kwargs for get_method)
METHOD_SPECS = {
    "EvoWiki": ("EvoWiki", {}),
}


# result subdir name per method (keeps different methods in different dirs)
def result_method_dir(name: str) -> str:
    return name


def available_methods() -> list:
    return list(METHOD_SPECS.keys())


def build_method(name: str, **override):
    if name not in METHOD_SPECS:
        raise KeyError(f"unknown method '{name}'. Available: {available_methods()}")
    module_subpath, kwargs = METHOD_SPECS[name]
    mod = _load(module_subpath)
    merged = dict(kwargs)
    merged.update(override)
    return mod.get_method(**merged)
