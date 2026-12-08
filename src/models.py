import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from config import Experiment
from src.metrics import Metrics


class RowCounter(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.n_samples_seen_ = len(X)
        return self

    def transform(self, X):
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class Preprocessor:
    @staticmethod
    def signed_log1p(x):
        return np.sign(x) * np.log1p(np.abs(x))

    @classmethod
    def build(cls, numeric_cols, categorical_cols, log_transform=Experiment.LOG_TRANSFORM, scale=True):
        steps = [("rows", RowCounter()), ("impute", SimpleImputer(strategy="median"))]
        if log_transform:
            steps.append(("log", FunctionTransformer(cls.signed_log1p, feature_names_out="one-to-one")))
        if scale:
            steps.append(("scale", StandardScaler()))
        parts = [("num", Pipeline(steps), list(numeric_cols))]
        if categorical_cols:
            parts.append(("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10,
                                               sparse_output=False), list(categorical_cols)))
        return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)


class SupervisedPipeline:
    def __init__(self, name, estimator, split, log_transform=True, scale=True):
        self.name = name
        prep = Preprocessor.build(split.numeric_cols, split.categorical_cols, log_transform, scale)
        self.pipe = Pipeline([("prep", prep), ("clf", estimator)])

    def fit(self, X, y, X_val=None, y_val=None):
        self.pipe.fit(X, y)
        return self

    def score(self, X):
        return self.pipe.predict_proba(X)[:, 1]

    def pipelines(self):
        return [self.pipe]

    def params(self):
        clf = self.pipe.named_steps["clf"]
        p = {k: v for k, v in clf.get_params().items()
             if isinstance(v, (int, float, str, bool, type(None)))}
        if hasattr(clf, "n_iter_"):
            p["n_iter"] = int(np.max(clf.n_iter_))
            p["converged"] = bool(np.max(clf.n_iter_) < clf.max_iter)
        return p


class BenignOnlyPipeline:
    def __init__(self, name, estimator, split, log_transform=True, scale=True):
        self.name = name
        prep = Preprocessor.build(split.numeric_cols, split.categorical_cols, log_transform, scale)
        self.pipe = Pipeline([("prep", prep), ("est", estimator)])

    def fit(self, X, y, X_val=None, y_val=None):
        self.pipe.fit(X[np.asarray(y) == 0])
        return self

    def score(self, X):
        return -self.pipe.score_samples(X)

    def pipelines(self):
        return [self.pipe]

    def params(self):
        est = self.pipe.named_steps["est"]
        return {k: v for k, v in est.get_params().items()
                if isinstance(v, (int, float, str, bool, type(None)))}


class HybridDetector:
    name = "hybrid"

    def __init__(self, split, seed=0, supervised="hgb", taus=None):
        self.supervised = ModelFactory.build(supervised, split, seed=seed)
        self.anomaly = ModelFactory.iforest(split, seed=seed)
        self.taus = taus or Experiment.HYBRID_TAUS
        self.tau = None
        self.val_fallback_share = None

    @staticmethod
    def combine(p_attack, anomaly_rank, tau):
        confident = np.abs(p_attack - 0.5) >= tau
        return np.where(confident, p_attack, np.maximum(p_attack, anomaly_rank))

    def anomaly_rank(self, X):
        scores = self.anomaly.score(X)
        return np.searchsorted(self.benign_train_scores, scores, side="right") / len(self.benign_train_scores)

    def fit(self, X, y, X_val=None, y_val=None):
        if X_val is None:
            raise ValueError("the hybrid needs validation data to pick tau")
        self.supervised.fit(X, y)
        self.anomaly.fit(X, y)
        self.benign_train_scores = np.sort(self.anomaly.score(X[np.asarray(y) == 0]))
        p_val = self.supervised.score(X_val)
        rank_val = self.anomaly_rank(X_val)
        best_recall = -1
        for tau in self.taus:
            s = self.combine(p_val, rank_val, tau)
            recall = Metrics.recall_at_threshold(y_val, s, Metrics.threshold_at_fpr(y_val, s))
            if recall > best_recall:
                best_recall, self.tau = recall, tau
        self.val_fallback_share = float(np.mean(np.abs(p_val - 0.5) < self.tau))
        return self

    def score(self, X):
        return self.combine(self.supervised.score(X), self.anomaly_rank(X), self.tau)

    def pipelines(self):
        return self.supervised.pipelines() + self.anomaly.pipelines()

    def params(self):
        return {"supervised": self.supervised.name, "tau": self.tau,
                "val_fallback_share": self.val_fallback_share}


class ModelFactory:
    NAMES = ["logreg", "rf", "hgb", "iforest", "hybrid"]

    @staticmethod
    def logreg(split, seed=0, **params):
        params = {**Experiment.MODEL_PARAMS["logreg"], **params}
        model = LogisticRegression(class_weight="balanced", solver="lbfgs", max_iter=2000,
                                   random_state=seed, **params)
        return SupervisedPipeline("logreg", model, split)

    @staticmethod
    def rf(split, seed=0, **params):
        params = {**Experiment.MODEL_PARAMS["rf"], **params}
        model = RandomForestClassifier(class_weight="balanced_subsample", n_jobs=Experiment.N_JOBS,
                                       random_state=seed, **params)
        return SupervisedPipeline("rf", model, split, log_transform=False, scale=False)

    @staticmethod
    def hgb(split, seed=0, **params):
        params = {**Experiment.MODEL_PARAMS["hgb"], **params}
        model = HistGradientBoostingClassifier(class_weight="balanced", max_iter=300,
                                               early_stopping=True, random_state=seed, **params)
        return SupervisedPipeline("hgb", model, split, log_transform=False, scale=False)

    @staticmethod
    def iforest(split, seed=0, **params):
        params = {**Experiment.MODEL_PARAMS["iforest"], **params}
        model = IsolationForest(n_jobs=Experiment.N_JOBS, random_state=seed, **params)
        return BenignOnlyPipeline("iforest", model, split, log_transform=True, scale=False)

    @staticmethod
    def hybrid(split, seed=0, **params):
        return HybridDetector(split, seed=seed, **params)

    @classmethod
    def build(cls, name, split, seed=0, **params):
        if name not in cls.NAMES:
            raise KeyError(f"unknown model {name!r}; choose from {cls.NAMES}")
        return getattr(cls, name)(split, seed=seed, **params)
