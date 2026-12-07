"""CSE 575 fairness experiment: baseline, reweighing, full repair, targeted repair.

Run:  python experiment.py      (writes four CSV files into results/)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler

N_SPLITS = 10      # random train/test splits per setting
TEST_SIZE = 0.3    # 70/30, stratified on the label
TOP_K = 3          # features repaired by targeted repair
N_SHUFFLES = 10    # permutations per feature when measuring influence
RESULTS = Path(__file__).parent / "results"

# Short, readable names for the German Credit columns.
GERMAN_NAMES = {
    "checking_status": "checking_account", "duration": "duration_months",
    "savings_status": "savings", "employment": "employment_since",
    "installment_commitment": "installment_rate", "property_magnitude": "property",
}


# ---------------------------------------------------------------- data

def load_adult():
    d = fetch_openml("adult", version=2, as_frame=True)
    X, y = d.data.copy(), (d.target == ">50K").astype(int).to_numpy()
    # group 1 is the advantaged group, group 0 the other one
    groups = {"sex": (X["sex"] == "Male").astype(int).to_numpy(),
              "race": (X["race"] == "White").astype(int).to_numpy()}
    return X.drop(columns=["sex", "race"]), y, groups


def load_german():
    d = fetch_openml("credit-g", version=1, as_frame=True)
    X, y = d.data.copy(), (d.target == "good").astype(int).to_numpy()
    groups = {"sex": X["personal_status"].astype(str).str.startswith("male").astype(int).to_numpy(),
              "age": (X["age"] >= 25).astype(int).to_numpy()}
    X = X.drop(columns=["personal_status", "age"]).rename(columns=GERMAN_NAMES)
    return X, y, groups


DATASETS = {"Adult": load_adult, "German Credit": load_german}


def impute(train, test):
    """Fill missing values using the training data only: median or most frequent value."""
    train, test = train.copy(), test.copy()
    for col in train.columns:
        if pd.api.types.is_numeric_dtype(train[col]):
            train[col], test[col] = train[col].astype(float), test[col].astype(float)
            fill = train[col].median()
        else:
            train[col], test[col] = train[col].astype(object), test[col].astype(object)
            fill = train[col].mode()[0]
        train[col], test[col] = train[col].fillna(fill), test[col].fillna(fill)
    return train, test


# ---------------------------------------------------------------- mitigation

def reweighing_weights(y, a):
    """Kamiran & Calders: W(g, y) = P(A=g) P(Y=y) / P(A=g, Y=y)."""
    w = np.ones(len(y))
    for g in (0, 1):
        for label in (0, 1):
            cell = (a == g) & (y == label)
            if cell.any():
                w[cell] = (a == g).mean() * (y == label).mean() / cell.mean()
    return w


def repair_numeric(train_col, a_train, col, a):
    """Feldman-style quantile repair: keep a value's rank within its group,
    but read the value at that rank from the median of the two group distributions."""
    ref = {g: np.sort(train_col[a_train == g]) for g in (0, 1)}
    out = np.empty(len(col))
    for g in (0, 1):
        x = col[a == g]
        # mid-rank quantile of each value within its own group's training values
        q = (np.searchsorted(ref[g], x, "left") + np.searchsorted(ref[g], x, "right")) / (2 * len(ref[g]))
        q = np.clip(q, 0, 1)
        # with two groups, the median of the two quantile functions is their mean
        out[a == g] = (np.quantile(ref[0], q) + np.quantile(ref[1], q)) / 2
    return out


def repair_categorical(train_col, a_train, col, a, rng):
    """Move some rows from over-represented categories to under-represented ones,
    so both groups end up with (in expectation) the same category frequencies."""
    cats = np.unique(train_col.astype(str))
    col = col.astype(str).copy()
    freq = {g: np.array([(train_col[a_train == g].astype(str) == c).mean() for c in cats]) for g in (0, 1)}
    target = (freq[0] + freq[1]) / 2
    for g in (0, 1):
        deficit = np.clip(target - freq[g], 0, None)
        if deficit.sum() == 0:
            continue
        original = col.copy()
        for i, c in enumerate(cats):
            surplus = freq[g][i] - target[i]
            if surplus <= 0:
                continue
            rows = np.flatnonzero((a == g) & (original == c))
            moved = rows[rng.random(len(rows)) < surplus / freq[g][i]]
            col[moved] = rng.choice(cats, size=len(moved), p=deficit / deficit.sum())
    return col.astype(object)


def repair(train, a_train, test, a_test, columns, seed):
    """Repair the given columns of train and test. All statistics come from train."""
    new_train, new_test = train.copy(), test.copy()
    for col in columns:
        tr, te = train[col].to_numpy(), test[col].to_numpy()
        if pd.api.types.is_numeric_dtype(train[col]):
            new_train[col] = repair_numeric(tr, a_train, tr, a_train)
            new_test[col] = repair_numeric(tr, a_train, te, a_test)
        else:
            # seeded by (split, column) so a column is repaired the same way in every method
            rng = np.random.default_rng([seed, train.columns.get_loc(col)])
            new_train[col] = repair_categorical(tr, a_train, tr, a_train, rng)
            new_test[col] = repair_categorical(tr, a_train, te, a_test, rng)
    return new_train, new_test


# ---------------------------------------------------------------- models

class Model:
    """Encoder plus classifier: kind is 'Logistic regression' or 'Naive Bayes'."""

    def __init__(self, kind, train, y, weights=None):
        self.kind = kind
        self.numeric = [c for c in train.columns if pd.api.types.is_numeric_dtype(train[c])]
        self.categorical = [c for c in train.columns if c not in self.numeric]
        self.encoder = ColumnTransformer([
            ("num", StandardScaler(), self.numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.categorical),
        ]).fit(train)
        Z, n = self.encoder.transform(train), len(self.numeric)
        if kind == "Logistic regression":
            self.lr = LogisticRegression(max_iter=2000).fit(Z, y, sample_weight=weights)
        else:  # Gaussian NB on numeric columns, multinomial NB on one-hot columns
            self.gauss = GaussianNB().fit(Z[:, :n], y, sample_weight=weights)
            self.multi = MultinomialNB().fit(Z[:, n:], y, sample_weight=weights)

    def predict(self, X):
        Z, n = self.encoder.transform(X), len(self.numeric)
        if self.kind == "Logistic regression":
            return self.lr.predict(Z)
        # both joint log-likelihoods include the class prior, so subtract it once
        score = (self.gauss.predict_joint_log_proba(Z[:, :n])
                 + self.multi.predict_joint_log_proba(Z[:, n:])
                 - np.log(self.gauss.class_prior_))
        return score.argmax(axis=1)


# ---------------------------------------------------------------- metrics

def metrics(y, pred, a):
    rate = [pred[a == g].mean() for g in (0, 1)]
    tpr = [pred[(a == g) & (y == 1)].mean() for g in (0, 1)]
    fpr = [pred[(a == g) & (y == 0)].mean() for g in (0, 1)]
    return {
        "accuracy": (pred == y).mean(),
        "disparate_impact": min(rate) / max(rate) if max(rate) > 0 else np.nan,
        "selection_rate_gap": abs(rate[0] - rate[1]),
        "eq_odds_gap": max(abs(tpr[0] - tpr[1]), abs(fpr[0] - fpr[1])),
    }


def influence(model, train, a, rng):
    """For each feature: mean |change in selection-rate gap| when that column is shuffled.
    Measured on the training data, so the test set plays no part in choosing features."""
    base = gap(model.predict(train), a)
    scores = {}
    for col in train.columns:
        changes = []
        for _ in range(N_SHUFFLES):
            shuffled = train.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            changes.append(abs(gap(model.predict(shuffled), a) - base))
        scores[col] = float(np.mean(changes))
    return scores


def gap(pred, a):
    return abs(pred[a == 0].mean() - pred[a == 1].mean())


# ---------------------------------------------------------------- experiment

def run_setting(dataset, kind, attr, X, y, a, seed):
    """One split of one setting. Returns (method rows, sweep rows, influence rows)."""
    idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=TEST_SIZE, stratify=y, random_state=seed)
    train, test = impute(X.iloc[idx_train], X.iloc[idx_test])
    y_train, y_test, a_train, a_test = y[idx_train], y[idx_test], a[idx_train], a[idx_test]
    key = {"dataset": dataset, "model": kind, "attribute": attr, "split": seed}
    rng = np.random.default_rng(seed)

    def evaluate(model, tr, te):
        return {"train": metrics(y_train, model.predict(tr), a_train),
                "test": metrics(y_test, model.predict(te), a_test)}

    def repaired(columns):
        tr, te = repair(train, a_train, test, a_test, columns, seed)
        return evaluate(Model(kind, tr, y_train), tr, te)

    baseline = Model(kind, train, y_train)
    scores = influence(baseline, train, a_train, rng)
    ranked = sorted(scores, key=scores.get, reverse=True)
    random_order = list(rng.permutation(train.columns))

    weighted = Model(kind, train, y_train, reweighing_weights(y_train, a_train))
    results = {
        "Baseline": evaluate(baseline, train, test),
        "Reweighing": evaluate(weighted, train, test),
        "Full repair": repaired(list(train.columns)),
        "Targeted repair": repaired(ranked[:TOP_K]),
    }
    rows = [{**key, "method": m, "set": s, **vals} for m, sets in results.items() for s, vals in sets.items()]

    sweep = []
    for k in range(len(ranked) + 1):
        for strategy, order in (("top-k proxies", ranked), ("random", random_order)):
            sweep.append({**key, "strategy": strategy, "k": k, **repaired(order[:k])["test"]})

    infl = [{**key, "feature": f, "influence": v} for f, v in scores.items()]
    return rows, sweep, infl


def main():
    RESULTS.mkdir(exist_ok=True)
    rows, sweep, infl, labels = [], [], [], []
    for dataset, load in DATASETS.items():
        X, y, groups = load()
        for attr, a in groups.items():
            p0, p1 = y[a == 0].mean(), y[a == 1].mean()
            labels.append({"dataset": dataset, "attribute": attr, "rate_group0": p0,
                           "rate_group1": p1, "ratio": min(p0, p1) / max(p0, p1)})
            for kind in ("Logistic regression", "Naive Bayes"):
                for seed in range(N_SPLITS):
                    r, s, i = run_setting(dataset, kind, attr, X, y, a, seed)
                    rows, sweep, infl = rows + r, sweep + s, infl + i
                print(f"done: {dataset} / {attr} / {kind}", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "results.csv", index=False)
    summary = results.drop(columns="split").groupby(
        ["dataset", "model", "attribute", "method", "set"]).agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(RESULTS / "summary.csv")
    pd.DataFrame(sweep).to_csv(RESULTS / "sweep.csv", index=False)
    pd.DataFrame(infl).to_csv(RESULTS / "influence.csv", index=False)
    pd.DataFrame(labels).to_csv(RESULTS / "label_rates.csv", index=False)


if __name__ == "__main__":
    main()
