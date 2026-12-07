"""Sanity checks on synthetic data.  Run:  python test_experiment.py"""
import numpy as np

from experiment import metrics, repair_categorical, repair_numeric, reweighing_weights

rng = np.random.default_rng(0)
a = rng.integers(0, 2, 20000)


def test_reweighing_makes_group_and_label_independent():
    y = (rng.random(len(a)) < np.where(a == 1, 0.6, 0.2)).astype(int)
    w = reweighing_weights(y, a)
    rates = [np.average(y[a == g], weights=w[a == g]) for g in (0, 1)]
    assert abs(rates[0] - rates[1]) < 1e-9


def test_numeric_repair_aligns_group_distributions():
    x = rng.normal(np.where(a == 1, 5.0, 0.0), 1.0)
    out = repair_numeric(x, a, x, a)
    for q in (0.1, 0.5, 0.9):
        assert abs(np.quantile(out[a == 0], q) - np.quantile(out[a == 1], q)) < 0.1


def test_categorical_repair_aligns_group_frequencies():
    x = np.where(rng.random(len(a)) < np.where(a == 1, 0.8, 0.2), "yes", "no").astype(object)
    out = repair_categorical(x, a, x, a, np.random.default_rng(1))
    assert abs((out[a == 0] == "yes").mean() - (out[a == 1] == "yes").mean()) < 0.02


def test_metrics_on_a_hand_computed_case():
    y = np.array([1, 0, 1, 0])
    pred = np.array([1, 0, 1, 1])
    group = np.array([0, 0, 1, 1])
    m = metrics(y, pred, group)
    assert m == {"accuracy": 0.75, "disparate_impact": 0.5, "selection_rate_gap": 0.5, "eq_odds_gap": 1.0}


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
