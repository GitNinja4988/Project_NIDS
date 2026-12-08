import os

for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(var, "1")

import argparse
import gc
import json
import time
import warnings

import pandas as pd

from config import Experiment, Paths
from src.analysis import Analysis
from src.data_io import DatasetLoader
from src.evaluate import Evaluator, GapTable, ResultStore
from src.models import ModelFactory
from src.splits import SplitMaker


class Job:
    def __init__(self, name, datasets, splits, keep_ports=False, full_only=False):
        self.name = name
        self.datasets = datasets
        self.splits = splits
        self.keep_ports = keep_ports
        self.full_only = full_only

    @property
    def tag(self):
        return "keep_ports" if self.keep_ports else ""


class CommandLine:
    SPLITS = ["random", "time", "predefined", "lofo", "cross"]
    DATASETS = ["cic", "unsw", "cic_improved"]
    PLAN = [
        Job("", ["cic", "unsw"], ["random", "time", "predefined", "lofo", "cross"]),
        Job("keep_ports", ["cic"], ["random", "time"], keep_ports=True),
        Job("corrected_cic", ["cic_improved"], ["random", "time"], full_only=True),
    ]

    @classmethod
    def parse(cls):
        parser = argparse.ArgumentParser(description="NIDS generalization-gap experiments")
        parser.add_argument("--scope", choices=["sample", "full"], default="sample")
        parser.add_argument("--full", action="store_true")
        parser.add_argument("--datasets", nargs="+", choices=cls.DATASETS)
        parser.add_argument("--splits", nargs="+", choices=cls.SPLITS)
        parser.add_argument("--models", nargs="+", default=ModelFactory.NAMES, choices=ModelFactory.NAMES)
        parser.add_argument("--seeds", nargs="+", type=int, default=Experiment.SEEDS)
        parser.add_argument("--keep-ports", action="store_true")
        parser.add_argument("--name", default="")
        parser.add_argument("--resume", action="store_true")
        parser.add_argument("--skip-analysis", action="store_true")
        args = parser.parse_args()
        if args.full:
            args.scope = "full"
        del args.full
        return args

    @classmethod
    def jobs(cls, args):
        if args.datasets or args.splits or args.keep_ports or args.name:
            name = args.name or ("keep_ports" if args.keep_ports else "")
            return [Job(name, args.datasets or ["cic", "unsw"], args.splits or ["random", "time", "predefined"],
                        keep_ports=args.keep_ports)]
        return [job for job in cls.PLAN if args.scope == "full" or not job.full_only]


class NewRun:
    def __init__(self, out_dir, resume):
        self.out_dir = out_dir
        self.resume = resume
        self.evaluator = Evaluator()

    def run(self, split, model_name, seed, tag):
        saved = ResultStore.run_path(self.out_dir, split.dataset, split.name, model_name, seed, tag)
        if self.resume and saved.exists():
            result = json.loads(saved.read_text())
        else:
            model = ModelFactory.build(model_name, split, seed=seed)
            result = self.evaluator.run(model, split, seed=seed, results_dir=self.out_dir, tag=tag)
        self.print_line(split, model_name, seed, result)
        return result

    @staticmethod
    def print_line(split, model_name, seed, r):
        line = (f"[run] {split.dataset:12s} {split.name:24s} {model_name:7s} seed={seed} "
                f"AUROC={r['auroc']:.4f} R@1%FPR={r['recall_at_1pct_fpr']:.4f} "
                f"testFPR={r['test_fpr_at_threshold']:.4f} fit={r['fit_seconds']:.1f}s")
        if r.get("heldout_recall") is not None:
            line += f" heldout={r['heldout_recall']:.3f}"
        print(line, flush=True)


class ResultTables:
    def __init__(self, out_dir, name):
        self.out_dir = out_dir
        self.suffix = f"__{name}" if name else ""
        self.summary_path = out_dir / ResultStore.summary_name(name)

    def save_summary(self, results):
        rows = [ResultStore.summary_row(r) for r in results]
        pd.DataFrame(rows).to_csv(self.summary_path, index=False)

    def save_gap_table(self, results):
        gaps = GapTable.build(results)
        pd.set_option("display.width", 200)
        pd.set_option("display.max_columns", 30)
        print("\n=== Generalization gap (mean over seeds; gap = random - protocol) ===")
        print(gaps[["dataset", "model", "split", "n_seeds", "auroc", "recall_at_1pct_fpr", "test_fpr",
                    "gap_recall_at_1pct_fpr"]].round(4).to_string(index=False))
        gaps.to_csv(self.out_dir / f"gap_table{self.suffix}.csv", index=False)

    def save_per_family(self, results):
        rows = [{"dataset": r["dataset"], "model": r["model"], "split": r["split"], "seed": r["seed"],
                 "family": family, "recall": d["recall"], "n": d["n"]}
                for r in results for family, d in r["per_family_recall"].items()]
        per_family = (pd.DataFrame(rows).groupby(["dataset", "model", "split", "family"])
                      .agg(recall=("recall", "mean"), n=("n", "mean")).reset_index())
        per_family.to_csv(self.out_dir / f"per_family_recall{self.suffix}.csv", index=False)

    def save_runtime(self, job, args, elapsed, n_runs):
        runtime = {"job": job.name or "main", "datasets": job.datasets, "splits": job.splits,
                   "keep_ports": job.keep_ports, "models": args.models, "seeds": args.seeds,
                   "scope": args.scope, "elapsed_seconds": round(elapsed, 2), "n_runs": n_runs}
        (self.out_dir / f"runtime{self.suffix}.json").write_text(json.dumps(runtime, indent=2))


class Experiments:
    def __init__(self, args):
        self.args = args
        self.out_dir = Paths.results(args.scope)
        self.loader = DatasetLoader()
        self.new_run = NewRun(self.out_dir, args.resume)

    def load(self, names):
        data = {d: self.loader.load(d, self.args.scope) for d in sorted(names)}
        for d, df in data.items():
            print(f"[data] {d} ({self.args.scope}): {len(df):,} flows, attack share {df['y'].mean():.3f}")
        return data

    def seeds(self, split_name):
        one_seed = (self.args.scope == "sample" and not self.args.splits
                    and split_name in Experiment.SAMPLE_ONE_SEED_SPLITS)
        return self.args.seeds[:1] if one_seed else self.args.seeds

    def saved_runs(self, job, dataset):
        paths = [ResultStore.run_path(self.out_dir, d, s, m, seed, job.tag)
                 for split_name in job.splits for d, s in SplitMaker.planned(split_name, dataset)
                 for seed in self.seeds(split_name) for m in self.args.models]
        if self.args.resume and all(p.exists() for p in paths):
            return [json.loads(p.read_text()) for p in paths]
        return None

    def run_dataset(self, job, dataset, splitter):
        saved = self.saved_runs(job, dataset)
        if saved is not None:
            print(f"[resume] {dataset}: {len(saved)} saved runs reused")
            return saved
        needed = {dataset} | ({"cic", "unsw"} if "cross" in job.splits and dataset in ("cic", "unsw") else set())
        data = self.load(needed)
        results = []
        for split_name in job.splits:
            for seed in self.seeds(split_name):
                for split in splitter.by_name(split_name, data, dataset, seed):
                    for model_name in self.args.models:
                        results.append(self.new_run.run(split, model_name, seed, job.tag))
                    del split
                    gc.collect()
        del data
        gc.collect()
        return results

    def run_job(self, job):
        start = time.perf_counter()
        print(f"\n##### job: {job.name or 'main'}  datasets={job.datasets}  splits={job.splits}")
        tables = ResultTables(self.out_dir, job.name)
        if tables.summary_path.exists():
            tables.summary_path.unlink()
        splitter = SplitMaker(drop_ports=not job.keep_ports)
        results = []
        for dataset in job.datasets:
            results += self.run_dataset(job, dataset, splitter)
        if not results:
            return 0
        tables.save_summary(results)
        tables.save_gap_table(results)
        tables.save_per_family(results)
        tables.save_runtime(job, self.args, time.perf_counter() - start, len(results))
        return len(results)

    def run(self):
        start = time.perf_counter()
        warnings.filterwarnings("ignore", category=UserWarning)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        n_runs = sum(self.run_job(job) for job in CommandLine.jobs(self.args))
        if not self.args.skip_analysis:
            Analysis(self.args.scope).run()
        elapsed = time.perf_counter() - start
        print(f"\nSaved to {self.out_dir}. Total runtime: {elapsed:.1f} s for {n_runs} runs.")


if __name__ == "__main__":
    Experiments(CommandLine.parse()).run()
