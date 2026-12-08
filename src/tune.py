import os

for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(var, "1")

import argparse
import itertools
import time
import warnings

import pandas as pd

from config import Experiment, Paths
from src.data_io import DatasetLoader
from src.metrics import Metrics
from src.models import ModelFactory
from src.splits import SplitMaker


class Tuner:
    def __init__(self, dataset, scope, seed=0):
        self.dataset = dataset
        self.scope = scope
        self.seed = seed
        self.split = SplitMaker().random(DatasetLoader().load(dataset, scope), seed=seed)

    def evaluate(self, name, params):
        start = time.perf_counter()
        model = ModelFactory.build(name, self.split, seed=self.seed, **params)
        model.fit(self.split.X_train, self.split.y_train)
        scores = model.score(self.split.X_val)
        threshold = Metrics.threshold_at_fpr(self.split.y_val, scores)
        return {"model": name, **params,
                "val_auprc": round(Metrics.auprc(self.split.y_val, scores), 4),
                "val_recall_at_1pct_fpr": round(Metrics.recall_at_threshold(self.split.y_val, scores, threshold), 4),
                "fit_seconds": round(time.perf_counter() - start, 2)}

    def run(self):
        rows = []
        for name, grid in Experiment.TUNING_GRID.items():
            for values in itertools.product(*grid.values()):
                row = self.evaluate(name, dict(zip(grid, values)))
                rows.append(row)
                print(row, flush=True)
        table = pd.DataFrame(rows)
        table["chosen_in_config"] = [all(r.get(k) == v or (pd.isna(r.get(k)) and v is None)
                                         for k, v in Experiment.MODEL_PARAMS[r["model"]].items() if k in Experiment.TUNING_GRID[r["model"]])
                                     for r in rows]
        table["best_on_val"] = False
        for name in Experiment.TUNING_GRID:
            part = table[table["model"] == name]
            table.loc[part["val_auprc"].idxmax(), "best_on_val"] = True
        out = Paths.results(self.scope) / f"tuning_{self.dataset}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        print(table.to_string(index=False))
        print("wrote", out)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cic", "unsw"], default="cic")
    parser.add_argument("--scope", choices=["sample", "full"], default="sample")
    args = parser.parse_args()
    Tuner(args.dataset, args.scope).run()
