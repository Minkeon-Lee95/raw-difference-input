"""Command line options shared by the scripts."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from diffchannel.config import DATASETS, load_config  # noqa: E402


def parser(description, evaluation=True, file_split=True):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    if file_split:
        p.add_argument("--file-split", default="main", help="KAIST only: main, repeat1 or repeat2")
    p.add_argument("--work", default=os.path.join(ROOT, "work"), help="folder of the prepared data")
    if evaluation:
        p.add_argument("--results", default=os.path.join(ROOT, "results"), help="folder of the scores")
        p.add_argument("--inputs", default="", help="comma-separated inputs (default: all five)")
        p.add_argument("--sources", default="", help="comma-separated source domains (default: all)")
        p.add_argument("--seeds", default="", help="comma-separated seeds (default: 42 to 46)")
        p.add_argument("--max-shots", type=int, default=None, help="largest number of shots (default: 10)")
        p.add_argument("--force", action="store_true", help="compute again even if the result file contains the requested scores")
    return p


def evaluation_arguments(args):
    cfg = load_config(args.dataset)

    def select(text, allowed, convert):
        chosen = [convert(x) for x in text.split(",") if x] or list(allowed)
        unknown = [x for x in chosen if x not in allowed]
        if unknown:
            raise SystemExit(f"unknown values {unknown}; choose from {list(allowed)}")
        return chosen

    shots = cfg["max_shots"] if args.max_shots is None else args.max_shots
    if not 0 <= shots <= cfg["max_shots"]:
        raise SystemExit(f"--max-shots must be between 0 and {cfg['max_shots']}")
    return cfg, select(args.inputs, cfg["inputs"], str), select(args.sources, cfg["domains"], int), select(args.seeds, cfg["seeds"], int), shots
