"""Scores of the models from 0-shot to 10-shot."""
import csv
import os
import time

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from . import ncc
from .config import pairs_of, unit_path
from .inputs import InputBuilder, channel_count
from .splits import source_sets, target_sets

FIELDS = ["dataset", "file_split", "model", "input", "source", "target", "seed", "query_set", "shot", "macro_f1", "confusion", "query_files"]


class Unit:
    """One result file: one input, source domain and seed."""

    def __init__(self, store, results, model, input_name, source, seed):
        self.store = store
        self.common = {"dataset": store.cfg["name"], "file_split": store.file_split, "model": model, "input": input_name, "source": source, "seed": seed}
        self.path = unit_path(results, store.cfg["name"], store.file_split, model, input_name, source, seed)
        self.rows = []

    def done(self, max_shots):
        if not os.path.exists(self.path):
            return False
        with open(self.path, encoding="utf-8", newline="") as fh:
            return max((int(row["shot"]) for row in csv.DictReader(fh)), default=-1) >= max_shots

    def add(self, target, target_set, shot, predicted):
        n = len(self.store.cfg["classes"])
        matrix = confusion_matrix(target_set.y_query, predicted, labels=list(range(n)))
        self.rows.append(dict(self.common, target=target, query_set=target_set.name, shot=shot,
                              macro_f1=repr(float(f1_score(target_set.y_query, predicted, average="macro", zero_division=0))),
                              confusion=" ".join(str(int(v)) for v in matrix.ravel()), query_files="|".join(target_set.query_files)))

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        # write to a temp file first so a killed run leaves no half file
        temporary = f"{self.path}.tmp{os.getpid()}"
        with open(temporary, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        os.replace(temporary, self.path)


def _report_skipped(n_files):
    if n_files:
        print(f"{n_files} result files already contain the requested scores and were skipped")


def run_ncc(store, results, inputs, sources, seeds, max_shots, force=False):
    n, skipped = len(store.cfg["classes"]), 0
    for source in sources:
        for seed in seeds:
            units = {i: Unit(store, results, "ncc", i, source, seed) for i in inputs}
            if not force:
                units = {i: u for i, u in units.items() if not u.done(max_shots)}
                skipped += len(inputs) - len(units)
            if not units:
                continue
            started = time.time()
            x_train, y_train = source_sets(store, source, seed)["train"]
            build = InputBuilder(x_train)
            for _, target in pairs_of(store.cfg, source):
                for t in target_sets(store, source, target, seed):
                    for i, unit in units.items():
                        x_query = build(t.x_query, i)
                        unit.add(target, t, 0, ncc.predict(build(x_train, i), y_train, x_query, n))
                        for k in range(1, max_shots + 1):
                            x, y = t.support[k]
                            unit.add(target, t, k, ncc.predict(build(x, i), y, x_query, n))
            for unit in units.values():
                unit.save()
            print(f"ncc {store.cfg['name']} {store.file_split} source {source} seed {seed}: {time.time() - started:.1f} s", flush=True)
    _report_skipped(skipped)


def run_protonet(store, results, inputs, sources, seeds, max_shots, device="cpu", force=False):
    from . import protonet
    n, skipped = len(store.cfg["classes"]), 0
    for source in sources:
        for seed in seeds:
            for i in inputs:
                unit = Unit(store, results, "protonet", i, source, seed)
                if not force and unit.done(max_shots):
                    skipped += 1
                    continue
                started = time.time()
                sets = source_sets(store, source, seed)
                x_train, y_train = sets["train"]
                build = InputBuilder(x_train)
                x_source, x_val = build(x_train, i), build(sets["val"][0], i)
                encoders, notes = {}, []
                for _, target in pairs_of(store.cfg, source):
                    # same source and same initial weights give the same encoder, so train it once
                    cycles = protonet.initialization_cycles(store.cfg, source, target)
                    if cycles not in encoders:
                        encoder = protonet.initial_encoder(store.cfg, seed, cycles, i, channel_count(i))
                        encoders[cycles], info = protonet.train(encoder, x_source, y_train, x_val, sets["val"][1], n, seed, device)
                        notes.append(f"{info['best_episode']}/{info['last_episode']}")
                    encoder = encoders[cycles]
                    for t in target_sets(store, source, target, seed):
                        x_query = build(t.x_query, i)
                        unit.add(target, t, 0, protonet.predict(encoder, x_source, y_train, x_query, n, device))
                        for k in range(1, max_shots + 1):
                            x, y = t.support[k]
                            unit.add(target, t, k, protonet.predict(encoder, build(x, i), y, x_query, n, device))
                unit.save()
                print(f"protonet {store.cfg['name']} {store.file_split} {i} source {source} seed {seed}: best/last episode "
                      f"{', '.join(notes)}, {time.time() - started:.1f} s", flush=True)
    _report_skipped(skipped)


def run_supervised(module, name, store, results, inputs, sources, seeds, max_shots, device, force=False):
    """ResNet18-ERM and DDDG."""
    import torch

    from . import last_layer
    n, skipped = len(store.cfg["classes"]), 0
    for source in sources:
        for i in inputs:
            for seed in seeds:
                unit = Unit(store, results, name, i, source, seed)
                if not force and unit.done(max_shots):
                    skipped += 1
                    continue
                started = time.time()
                sets = source_sets(store, source, seed, shuffled=False)
                build = InputBuilder(sets["train"][0])
                model, info = module.train(build(sets["train"][0], i), sets["train"][1], build(sets["val"][0], i), sets["val"][1], n, seed, device)
                layer = module.last_layer(model)
                for _, target in pairs_of(store.cfg, source):
                    for t in target_sets(store, source, target, seed):
                        z_query = module.embed(model, build(t.x_query, i))
                        unit.add(target, t, 0, last_layer.predict(layer, z_query))
                        for k in range(1, max_shots + 1):
                            x, y = t.support[k]
                            z = module.embed(model, build(x, i))
                            new = last_layer.retrain(layer, z, torch.from_numpy(np.asarray(y)).to(z.device), seed)
                            unit.add(target, t, k, last_layer.predict(new, z_query))
                unit.save()
                print(f"{name} {store.cfg['name']} {store.file_split} {i} source {source} seed {seed}: best/last epoch "
                      f"{info['best_epoch']}/{info['last_epoch']}, {time.time() - started:.1f} s", flush=True)
    _report_skipped(skipped)
