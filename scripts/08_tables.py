"""Step 8: Tables II, III, V, VI and VII and the numbers in Figs. 8, 9, 11 and 12."""
import argparse
import os

from _cli import ROOT

import numpy as np
import pandas as pd

from diffchannel import stats
from diffchannel.config import DATASETS, INPUT_TITLES, MODEL_TITLES, MODELS, load_config, pairs_of
from diffchannel.store import Store, limits_path

D = stats.DIFFERENCE


def load_all(results):
    out = {}
    for dataset in DATASETS:
        for model in MODELS:
            tables = {s: stats.load_scores(results, dataset, model, s) for s in load_config(dataset)["file_splits"]}
            out[dataset, model] = {s: t for s, t in tables.items() if t is not None}
    return out


def missing_files(rows, cfg, inputs):
    existing = set(rows.groupby(["input", "source", "seed"]).groups)
    return sum((i, s, seed) not in existing for i in inputs for s in cfg["domains"] for seed in cfg["seeds"])


def incomplete_runs(scores):
    lines = []
    for (dataset, model), tables in scores.items():
        cfg = load_config(dataset)
        for split, rows in tables.items():
            inputs = cfg["inputs"] if split == "main" else cfg["raw_inputs"] + [D]
            absent = missing_files(rows, cfg, inputs)
            short = int((rows.groupby(["input", "source", "seed"])["shot"].max() < cfg["max_shots"]).sum())
            if absent or short:
                total = len(inputs) * len(cfg["domains"]) * len(cfg["seeds"])
                lines.append(f"  {dataset}, {model}, {split}: {absent} of {total} result files missing, {short} files with fewer than {cfg['max_shots']} shots")
    return lines


def score_table(scores, dataset):
    cfg, rows = load_config(dataset), []
    for model in MODELS:
        if "main" not in scores[dataset, model]:
            continue
        t = scores[dataset, model]["main"]
        row = {"dataset": cfg["title"], "model": MODEL_TITLES[model]}
        for i in ("DE", "NDE", "DE-NDE", "DE_NDE", "DE_DE-NDE"):
            row[INPUT_TITLES[i]] = stats.score(t, i, 0)
        # no difference from an unfinished run
        if missing_files(t, cfg, ["DE", D]):
            row.update({"difference": np.nan, "CI low": np.nan, "CI high": np.nan})
        else:
            d = stats.paired_by_pair(t, D, "DE")["difference"]
            low, high = stats.bootstrap_interval(d, [cfg["bootstrap_seed"], cfg["bootstrap"][model]["DE"]], cfg["bootstrap_resamples"])
            row.update({"difference": d.mean(), "CI low": low, "CI high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def adjusted_p_values(scores):
    raw, files, out = {"DE": {}, "best": {}}, {}, {}
    for dataset in load_config("inhouse")["test_datasets"]:
        cfg = load_config(dataset)
        for model in MODELS:
            tables = scores[dataset, model]
            if set(tables) != set(cfg["file_splits"]) or any(missing_files(t, cfg, cfg["raw_inputs"] + [D]) for t in tables.values()):
                continue
            for comparison in raw:
                other = "DE" if comparison == "DE" else stats.best_raw_input(cfg, list(tables.values()))
                d = pd.concat([stats.file_differences(t, D, other, len(cfg["classes"])) for t in tables.values()])
                test = stats.paired_t_test(d)
                raw[comparison][dataset, model] = test["p"]
                files[dataset] = test["files"]
    # Holm needs all 12 tests, otherwise the raw p-values are returned
    complete = len(raw["DE"]) == len(load_config("inhouse")["test_datasets"]) * len(MODELS)
    for comparison, p in raw.items():
        for key, value in (stats.holm(p) if complete else p).items():
            out[(comparison,) + key] = value
    return out, files, complete


def test_table(scores, dataset, p_values):
    cfg, rows = load_config(dataset), []
    for model in MODELS:
        if "main" not in scores[dataset, model]:
            continue
        t = scores[dataset, model]["main"]
        if missing_files(t, cfg, cfg["raw_inputs"] + [D]):
            continue
        de = stats.paired_by_pair(t, D, "DE")
        best = stats.best_raw_input(cfg, [t])
        other = stats.paired_by_pair(t, D, best)
        low, high = stats.bootstrap_interval(other["difference"], [cfg["bootstrap_seed"], cfg["bootstrap"][model][best]], cfg["bootstrap_resamples"])
        rows.append({"dataset": cfg["title"], "model": MODEL_TITLES[model], "gav compared with DE": stats.hedges_gav(de["a"], de["b"]),
                     "p compared with DE": p_values.get(("DE", dataset, model), np.nan), "best raw input": INPUT_TITLES[best],
                     "difference from it": other["difference"].mean(), "CI low": low, "CI high": high,
                     "p compared with it": p_values.get(("best", dataset, model), np.nan)})
    return pd.DataFrame(rows)


def _range(values):
    return str(values.min()) if values.min() == values.max() else f"{values.min()}-{values.max()}"


def domain_table(work):
    rows = []
    for dataset in DATASETS:
        if not os.path.exists(limits_path(work, dataset, "main")):
            continue
        cfg = load_config(dataset)
        store = Store(cfg, work)
        ratios = [max(p) / min(p) for p in pairs_of(cfg)]
        files = store.table.groupby(["domain", "class"])["file"].nunique()
        segments = store.table.groupby("record").size()
        rows.append({"dataset": cfg["title"], "domains (rpm)": ", ".join(map(str, cfg["domains"])), "pairs": len(ratios),
                     "speed ratio": f"{min(ratios):.3f}-{max(ratios):.3f}", "files per class": _range(files),
                     "segments per file": _range(segments),
                     "lower limits (Hz)": ", ".join(str(store.lower_limit[d]) for d in cfg["domains"]), "upper limit (Hz)": cfg["upper_limit_hz"]})
    return pd.DataFrame(rows)


def figure_numbers(scores, dataset, out):
    cfg = load_config(dataset)
    by_pair, by_shot, by_class, by_set = [], [], [], []
    for model in MODELS:
        if "main" not in scores[dataset, model]:
            continue
        t = scores[dataset, model]["main"]
        for i in [i for i in cfg["inputs"] if (t["input"] == i).any()]:
            # Figs. 8 and 11
            for (s, g), v in stats.by_pair_and_seed(t, i, 0).groupby(level=["source", "target"]).mean().items():
                by_pair.append({"model": model, "input": i, "source": s, "target": g, "speed ratio": max(s, g) / min(s, g), "score": v})
            # Figs. 9 and 12
            for k in sorted(t["shot"].unique()):
                by_shot.append({"model": model, "input": i, "shot": k, "score": stats.score(t, i, k)})
            zero = t[(t["input"] == i) & (t["shot"] == 0)]
            recall = pd.DataFrame(stats.recalls(zero, len(cfg["classes"])), columns=cfg["classes"])
            recall["pair"] = list(zip(zero["source"], zero["target"]))
            by_class.append({"model": model, "input": i, **recall.groupby("pair").mean().mean().to_dict()})
            if dataset == "cwru":
                for size, g in zero.groupby("query_set"):
                    by_set.append({"model": model, "input": i, "defect size of the query file (in)": size, "score": g["macro_f1"].mean()})
    for name, rows in (("score_by_pair", by_pair), ("score_by_shot", by_shot), ("recall_by_class", by_class), ("score_by_defect_size", by_set)):
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(out, f"{dataset}_{name}.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default=os.path.join(ROOT, "work"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=None, help="folder of the tables (default: <results>/tables)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.results, "tables")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 60)

    def write(name, title, table):
        if len(table):
            table.to_csv(os.path.join(out, name + ".csv"), index=False)
            formats = {c: (lambda v: f"{v:.2g}") for c in table.columns if c.startswith("p compared")}
            print(f"\n{title}\n{table.to_string(index=False, formatters=formats, float_format=lambda v: f'{v:.3f}', na_rep='-')}")

    scores = load_all(args.results)
    domains = domain_table(args.work)
    if not any(scores.values()) and not len(domains):
        raise SystemExit(f"no lower limits were found in {args.work} and no result files in {args.results}; run steps 1 and 2 for Table V "
                         "and steps 1 to 6 for the other tables")
    os.makedirs(out, exist_ok=True)
    p_values, files, complete = adjusted_p_values(scores)
    public = [d for d in DATASETS if d != "inhouse"]
    write("table2", "Table II", score_table(scores, "inhouse"))
    write("table3", "Table III", test_table(scores, "inhouse", p_values))
    write("table5", "Table V", domains)
    write("table6", "Table VI", pd.concat([score_table(scores, d) for d in public]))
    write("table7", "Table VII", pd.concat([test_table(scores, d, p_values) for d in public]))
    if p_values:
        print(f"\nNumber of files in the paired t-test: {files}")
        if not complete:
            print("The p-values are not adjusted: the Holm adjustment needs the results of all models on the three test datasets, "
                  "for KAIST including the file splits repeat1 and repeat2.")
    for dataset in DATASETS:
        figure_numbers(scores, dataset, out)
    incomplete = incomplete_runs(scores)
    if incomplete:
        print("\nIncomplete runs: the scores are averages over the existing result files, and the comparisons that need missing files are left out.")
        print("\n".join(incomplete))
    if not any(scores.values()):
        print(f"\nNo result files were found in {args.results}; only Table V was written.")
    print(f"\nTables written to {out}")
