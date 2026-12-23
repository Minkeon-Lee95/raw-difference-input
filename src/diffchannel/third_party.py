"""Loads the code placed in third_party/."""
import importlib.util
import os
import sys

from .config import ROOT

THIRD_PARTY = os.path.join(ROOT, "third_party")


def load(relative_path, module_name):
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = os.path.join(THIRD_PARTY, relative_path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"third_party/{relative_path} was not found. It belongs to another repository; see third_party/README.md.")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    folder = os.path.dirname(path)
    sys.path.insert(0, folder)  # it may import files next to it
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(folder)
    return module
