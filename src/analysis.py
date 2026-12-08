import os

for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(var, "1")

import argparse
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from config import Experiment, Paths
from src.data_io import DatasetLoader
from src.metrics import Metrics
from src.models import HybridDetector, ModelFactory
from src.splits import SplitMaker

MODEL_ORDER = ["logreg", "rf", "hgb", "iforest", "hybrid"]


class RunTables:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.all_runs = [json.loads(p.read_text()) for p in sorted((out_dir / "runs").glob("*.json"))]
        self.runs = self.tagged("")

    def tagged(self, tag):
        return [r for r in self.all_runs if r.get("tag", "") == tag]

    def main_table(self):
        df = pd.DataFrame([{k: r.get(k) for k in ["dataset", "model", "split", "seed", "auroc",
                                                  "recall_at_1pct_fpr", "test_fpr_at_threshold",
                                                  "heldout_recall"]} for r in self.runs])
        df["heldout_recall"] = df["heldout_recall"].astype(float)
        df["protocol"] = df["split"].where(~df["split"].str.startswith("lofo:"), "lofo (mean)")
        return (df.groupby(["dataset", "protocol", "model"])
                .agg(auroc=("auroc", "mean"), recall_at_1pct_fpr=("recall_at_1pct_fpr", "mean"),
                     recall_sd=("recall_at_1pct_fpr", "std"),
                     test_fpr=("test_fpr_at_threshold", "mean"),
                     heldout_recall=("heldout_recall", "mean"), runs=("seed", "count"))
                .reset_index())

    def family_recall(self, runs=None):
        rows = [{"dataset": r["dataset"], "model": r["model"], "split": r["split"], "seed": r["seed"],
                 "family": f, "recall": d["recall"], "n": d["n"]}
                for r in (self.runs if runs is None else runs) for f, d in r["per_family_recall"].items()]
        return pd.DataFrame(rows)

    def heldout(self):
        fam = self.family_recall()
        lofo = fam[fam["split"] == "lofo:" + fam["family"]]
        lofo = lofo.groupby(["dataset", "family", "model"])["recall"].agg(["mean", "std"]).reset_index()
        lofo.columns = ["dataset", "family", "model", "heldout_recall", "heldout_sd"]
        rand = (fam[fam["split"] == "random"].groupby(["dataset", "family", "model"])["recall"]
                .mean().rename("random_recall").reset_index())
        table = lofo.merge(rand, on=["dataset", "family", "model"], how="left")
        table["gap"] = table["random_recall"] - table["heldout_recall"]
        return table

    def time_families(self, dataset="cic"):
        fam = self.family_recall()
        part = fam[(fam["split"] == "time") & (fam["dataset"] == dataset)]
        if part.empty:
            return None
        return part.groupby(["family", "model"])["recall"].mean().unstack().reindex(columns=MODEL_ORDER)

    def ports_ablation(self):
        ports = self.tagged("keep_ports")
        if not ports:
            return None
        kept = {(r["model"], r["seed"]) for r in ports}
        base = [r for r in self.runs if (r["model"], r["seed"]) in kept]
        rows = []
        for setting, runs in [("ports dropped", base), ("ports kept", ports)]:
            for r in runs:
                if r["split"] in ("random", "time") and r["dataset"] == "cic":
                    rows.append({"setting": setting, "model": r["model"], "split": r["split"],
                                 "seed": r["seed"], "auroc": r["auroc"],
                                 "recall_at_1pct_fpr": r["recall_at_1pct_fpr"],
                                 "test_fpr": r["test_fpr_at_threshold"],
                                 **{f"recall[{f}]": d["recall"] for f, d in r["per_family_recall"].items()}})
        df = pd.DataFrame(rows)
        return (df.groupby(["split", "model", "setting"]).agg(
            n_seeds=("seed", "nunique"), **{c: (c, "mean") for c in df.columns
                                            if c not in ("split", "model", "setting", "seed")})
                .reset_index())

    def corrected_cic(self):
        rows = []
        for r in self.runs:
            if r["dataset"] in ("cic", "cic_improved") and r["split"] in ("random", "time"):
                rows.append({"release": "original" if r["dataset"] == "cic" else "corrected",
                             "split": r["split"], "model": r["model"], "seed": r["seed"],
                             "auroc": r["auroc"], "recall_at_1pct_fpr": r["recall_at_1pct_fpr"],
                             "test_fpr": r["test_fpr_at_threshold"],
                             **{f"recall[{f}]": d["recall"] for f, d in r["per_family_recall"].items()}})
        df = pd.DataFrame(rows)
        if df.empty or "corrected" not in set(df["release"]):
            return None
        return (df.groupby(["split", "model", "release"]).agg(
            n_seeds=("seed", "nunique"), **{c: (c, "mean") for c in df.columns
                                            if c not in ("split", "model", "release", "seed")})
                .reset_index())


class ErrorAnalysis:
    def __init__(self, df, dataset="cic"):
        self.df = df
        self.dataset = dataset

    def benign_overlap(self):
        rows = []
        families = self.df["family"].to_numpy()
        for drop_ports in [True, False]:
            numeric, categorical = SplitMaker.feature_columns(self.df, self.dataset, drop_ports)
            hashes = SplitMaker.row_hashes(self.df[numeric + categorical])
            benign_hashes = hashes[families == "benign"]
            for family in sorted(set(families) - {"benign"}):
                rows_f = families == family
                rows.append({"family": family, "ports_dropped": drop_ports, "n": int(rows_f.sum()),
                             "share_identical_to_benign": float(np.isin(hashes[rows_f], benign_hashes).mean())})
        return pd.DataFrame(rows)

    def feature_differences(self, seed=0, max_rows=20000):
        rng = np.random.default_rng(seed)
        numeric, _ = SplitMaker.feature_columns(self.df, self.dataset)
        families = self.df["family"].to_numpy()

        def take(rows):
            idx = np.flatnonzero(rows)
            return idx if len(idx) <= max_rows else rng.choice(idx, max_rows, replace=False)

        benign = self.df.iloc[take(families == "benign")]
        rows = []
        for family in sorted(set(families) - {"benign"}):
            part = self.df.iloc[take(families == family)]
            ks = {c: ks_2samp(benign[c].dropna(), part[c].dropna()).statistic for c in numeric}
            top = sorted(ks, key=ks.get, reverse=True)[:3]
            rows.append({"family": family, "n": int((families == family).sum()),
                         "median_ks": float(np.median(list(ks.values()))),
                         "features_with_ks_over_0.5": int(sum(v > 0.5 for v in ks.values())),
                         "most_different_features": "; ".join(f"{c} ({ks[c]:.2f})" for c in top)})
        return pd.DataFrame(rows)

    def family_profiles(self):
        rows = []
        for family, part in self.df.groupby("family"):
            port_counts = part["Destination Port"].value_counts(normalize=True)
            rows.append({"family": family, "n": len(part),
                         "median_flow_duration_ms": part["Flow Duration"].median() / 1000,
                         "median_fwd_packets": part["Total Fwd Packets"].median(),
                         "median_bwd_packets": part["Total Backward Packets"].median(),
                         "share_zero_fwd_payload": float((part["Total Length of Fwd Packets"] == 0).mean()),
                         "top_destination_port": int(port_counts.index[0]),
                         "share_on_top_port": float(port_counts.iloc[0]),
                         "distinct_ports": int(part["Destination Port"].nunique())})
        return pd.DataFrame(rows)

    def anomaly_rank_by_family(self, seed=0):
        split = SplitMaker().random(self.df, seed)
        model = ModelFactory.build("iforest", split, seed=seed).fit(split.X_train, split.y_train)
        benign_scores = np.sort(model.score(split.X_train[split.y_train == 0]))
        rank = np.searchsorted(benign_scores, model.score(split.X_test), side="right") / len(benign_scores)
        rows = []
        for family in sorted(set(split.fam_test)):
            r = rank[split.fam_test == family]
            rows.append({"family": family, "n_test": len(r), "median_rank": float(np.median(r)),
                         "share_rank_over_0.99": float(np.mean(r > 0.99))})
        return pd.DataFrame(rows)

    @staticmethod
    def hybrid_tau_diagnostic(df, seeds):
        rows = []
        maker = SplitMaker()
        for seed in seeds:
            for split in [maker.time(df, seed), *maker.lofo_all(df, seed)]:
                hybrid = ModelFactory.build("hybrid", split, seed=seed)
                hybrid.fit(split.X_train, split.y_train, split.X_val, split.y_val)
                p_val, rank_val = hybrid.supervised.score(split.X_val), hybrid.anomaly_rank(split.X_val)
                p_test, rank_test = hybrid.supervised.score(split.X_test), hybrid.anomaly_rank(split.X_test)
                for tau in Experiment.HYBRID_TAUS:
                    threshold = Metrics.threshold_at_fpr(split.y_val, HybridDetector.combine(p_val, rank_val, tau))
                    s = HybridDetector.combine(p_test, rank_test, tau)
                    if split.heldout_family:
                        recall = float(np.mean(s[split.fam_test == split.heldout_family] > threshold))
                    else:
                        recall = Metrics.recall_at_threshold(split.y_test, s, threshold)
                    rows.append({"split": split.name, "seed": seed, "tau": tau,
                                 "chosen_on_val": tau == hybrid.tau, "test_recall": recall,
                                 "test_fallback_share": float(np.mean(np.abs(p_test - 0.5) < tau))})
        return pd.DataFrame(rows)


class Figures:
    @staticmethod
    def save(fig, path):
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def recall_by_protocol(self, table, path):
        panels = [("cic", ["random", "time", "lofo (mean)"]), ("unsw", ["random", "predefined", "lofo (mean)"])]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        x = np.arange(len(MODEL_ORDER))
        for ax, (dataset, protocols) in zip(axes, panels):
            for i, protocol in enumerate(protocols):
                part = table[(table["dataset"] == dataset) & (table["protocol"] == protocol)]
                part = part.set_index("model").reindex(MODEL_ORDER)
                values = part["heldout_recall"] if protocol.startswith("lofo") else part["recall_at_1pct_fpr"]
                label = "LOFO (held-out family)" if protocol.startswith("lofo") else protocol
                ax.bar(x + (i - 1) * 0.27, values, 0.27, label=label)
            ax.set_xticks(x, MODEL_ORDER)
            ax.set_ylim(0, 1.15)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.set_title("CIC-IDS2017" if dataset == "cic" else "UNSW-NB15")
            ax.legend(loc="upper right", fontsize=8, ncol=3)
        axes[0].set_ylabel("recall at 1% FPR (higher is better)")
        fig.suptitle("Recall at 1% FPR by evaluation protocol (mean over seeds)")
        self.save(fig, path)

    def heatmap(self, values, title, path):
        fig, ax = plt.subplots(figsize=(7, 0.5 * len(values) + 1.5))
        im = ax.imshow(values.to_numpy(dtype=float), vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(values.shape[1]), values.columns)
        ax.set_yticks(range(values.shape[0]), values.index)
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                v = values.iat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            color="white" if v < 0.6 else "black", fontsize=8)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="recall")
        self.save(fig, path)

    def paired_bars(self, table, column, settings, title, path):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        x = np.arange(len(MODEL_ORDER))
        for ax, split in zip(axes, ["random", "time"]):
            part = table[table["split"] == split]
            for i, setting in enumerate(settings):
                v = part[part[column] == setting].set_index("model").reindex(MODEL_ORDER)
                ax.bar(x + (i - 0.5) * 0.4, v["recall_at_1pct_fpr"], 0.4, label=setting)
            ax.set_xticks(x, MODEL_ORDER)
            ax.set_title(f"{split} split")
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("recall at 1% FPR (higher is better)")
        axes[0].legend()
        fig.suptitle(title)
        self.save(fig, path)


class Analysis:
    def __init__(self, scope, data_tables=True, diagnostic=False):
        self.scope = scope
        self.out_dir = Paths.results(scope)
        self.tables_dir = self.out_dir / "analysis"
        self.figures_dir = self.out_dir / "figures"
        self.data_tables = data_tables
        self.diagnostic = diagnostic
        self.figures = Figures()

    def write(self, table, name, index=False):
        if table is not None:
            table.to_csv(self.tables_dir / name, index=index)

    def run(self):
        warnings.filterwarnings("ignore", category=UserWarning)
        self.tables_dir.mkdir(exist_ok=True)
        self.figures_dir.mkdir(exist_ok=True)
        runs = RunTables(self.out_dir)
        table = runs.main_table()
        self.write(table, "main_table.csv")
        held = runs.heldout()
        self.write(held, "lofo_heldout_recall.csv")
        self.figures.recall_by_protocol(table, self.figures_dir / "recall_by_protocol.png")
        for dataset in sorted(held["dataset"].unique()):
            grid = (held[held["dataset"] == dataset]
                    .pivot(index="family", columns="model", values="heldout_recall").reindex(columns=MODEL_ORDER))
            self.figures.heatmap(grid, f"{dataset}: recall on the held-out family (LOFO)",
                                 self.figures_dir / f"lofo_heatmap_{dataset}.png")
        time_fam = runs.time_families()
        if time_fam is not None:
            self.write(time_fam, "time_split_family_recall.csv", index=True)
            self.figures.heatmap(time_fam, "CIC time split: recall per Friday family",
                                 self.figures_dir / "time_split_families.png")
        ablation = runs.ports_ablation()
        if ablation is not None:
            self.write(ablation, "ports_ablation.csv")
            self.figures.paired_bars(ablation, "setting", ["ports dropped", "ports kept"],
                                     "Port ablation on CIC-IDS2017: port columns dropped vs kept",
                                     self.figures_dir / "ports_ablation.png")
        corrected = runs.corrected_cic()
        if corrected is not None:
            self.write(corrected, "corrected_cic.csv")
            self.figures.paired_bars(corrected, "release", ["original", "corrected"],
                                     "CIC-IDS2017 original vs corrected release",
                                     self.figures_dir / "corrected_cic.png")
        if self.data_tables:
            errors = ErrorAnalysis(DatasetLoader().load("cic", self.scope))
            self.write(errors.benign_overlap(), "benign_overlap_cic.csv")
            self.write(errors.feature_differences(), "feature_differences_cic.csv")
            self.write(errors.family_profiles(), "family_profiles_cic.csv")
            self.write(errors.anomaly_rank_by_family(), "anomaly_rank_by_family_cic.csv")
        if self.diagnostic:
            diag = ErrorAnalysis.hybrid_tau_diagnostic(DatasetLoader().load("cic", "sample"), Experiment.SEEDS)
            self.write(diag, "hybrid_tau_diagnostic_sample.csv")
        cols = ["dataset", "protocol", "model", "auroc", "recall_at_1pct_fpr", "test_fpr", "heldout_recall", "runs"]
        print("\n=== Main table (mean over seeds) ===")
        print(table[cols].round(3).to_string(index=False))
        print("wrote", self.tables_dir, "and", self.figures_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["sample", "full"], default="sample")
    parser.add_argument("--skip-data-tables", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    Analysis(args.scope, data_tables=not args.skip_data_tables, diagnostic=args.diagnostic).run()
