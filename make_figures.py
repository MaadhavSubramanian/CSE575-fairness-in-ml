"""Turn results/*.csv into the report's figures and LaTeX tables.

Run after experiment.py:  python make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
FIGURES, TABLES = ROOT / "report" / "figures", ROOT / "report" / "tables"

SETTINGS = {"Adult": ["sex", "race"], "German Credit": ["sex", "age"]}
FILE_KEY = {"Adult": "adult", "German Credit": "german"}
MODELS = ["Logistic regression", "Naive Bayes"]
SHORT = {"Logistic regression": "LR", "Naive Bayes": "NB"}
METHODS = {"Baseline": "o", "Reweighing": "s", "Full repair": "D", "Targeted repair": "^"}  # markers

# Grayscale figures go in the report, colour copies in figures/ for the GitHub page.
# Marker shapes and line styles are the same in both, so colour is never the only cue.
PALETTES = {
    FIGURES: {"Baseline": "white", "Reweighing": "0.65", "Full repair": "0.35", "Targeted repair": "black",
              "bar": "0.6", "top": "black", "random": "0.55"},
    ROOT / "figures": {"Baseline": "#8a8a85", "Reweighing": "#2a78d6", "Full repair": "#eb6834",
                       "Targeted repair": "#1baf7a", "bar": "#2a78d6", "top": "#2a78d6", "random": "#eb6834"},
}


def read(name):
    return pd.read_csv(ROOT / "results" / name)


def panels(dataset):
    """A 2x2 grid with one panel per (attribute, model)."""
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.4))
    cells = [(attr, model) for attr in SETTINGS[dataset] for model in MODELS]
    for ax, (attr, model) in zip(axes.flat, cells):
        ax.set_title(f"{dataset}, {attr}, {model}", fontsize=8.5)
        ax.tick_params(labelsize=7)
    return fig, list(zip(axes.flat, cells))


def save(fig, path, handles=None):
    top = 1.0
    if handles:
        fig.legend(*handles, loc="upper center", ncol=len(handles[0]), fontsize=8, frameon=False)
        top = 0.94
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, dpi=250)
    plt.close(fig)


def pick(df, **where):
    for column, value in where.items():
        df = df[df[column] == value]
    return df


def figures(results, sweep, influence, out, colors):
    for dataset in SETTINGS:
        fig, cells = panels(dataset)
        for ax, (attr, model) in cells:
            d = pick(influence, dataset=dataset, attribute=attr, model=model)
            s = d.groupby("feature")["influence"].agg(["mean", "std"]).nlargest(8, "mean")[::-1]
            ax.barh(s.index, s["mean"], xerr=s["std"], color=colors["bar"], edgecolor="black", linewidth=0.5)
            ax.set_xlim(left=0)
            ax.locator_params(axis="x", nbins=5)  # more ticks than this overlap
            ax.set_xlabel("mean |change in selection rate gap|", fontsize=7)
        save(fig, out / f"proxy_{FILE_KEY[dataset]}.png")

        fig, cells = panels(dataset)
        for ax, (attr, model) in cells:
            d = pick(results, dataset=dataset, attribute=attr, model=model, set="test")
            for method, marker in METHODS.items():
                m = pick(d, method=method)
                ax.errorbar(m["eq_odds_gap"].mean(), m["accuracy"].mean(), xerr=m["eq_odds_gap"].std(),
                            yerr=m["accuracy"].std(), fmt=marker, mfc=colors[method], mec="black", ecolor="0.6",
                            ms=7, elinewidth=0.8, label=method)
            ax.set_xlabel("equalized odds gap", fontsize=7)
            ax.set_ylabel("accuracy", fontsize=7)
        save(fig, out / f"tradeoff_{FILE_KEY[dataset]}.png", cells[0][0].get_legend_handles_labels())

        fig, cells = panels(dataset)
        for ax, (attr, model) in cells:
            d = pick(sweep, dataset=dataset, attribute=attr, model=model)
            for strategy, style in (("top-k proxies", dict(color=colors["top"], ls="-", marker="o")),
                                    ("random", dict(color=colors["random"], ls="--", marker="s", mfc="white"))):
                s = pick(d, strategy=strategy).groupby("k")["disparate_impact"].agg(["mean", "std"])
                ax.plot(s.index, s["mean"], ms=3.5, lw=1.2, label=strategy, **style)
                ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"],
                                color=style["color"], alpha=0.12, lw=0)
            ax.axvline(3, color="black", ls=":", lw=0.8)
            ax.set_xlabel("number of repaired features k", fontsize=7)
            ax.set_ylabel("disparate impact ratio", fontsize=7)
        save(fig, out / f"sweep_{FILE_KEY[dataset]}.png", cells[0][0].get_legend_handles_labels())


def write_table(name, columns, header, rows, break_after=None):
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header, r"\midrule"]
    for i, row in enumerate(rows):
        lines.append(" & ".join(row) + r" \\")
        if i + 1 == break_after:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def tables(results, sweep, influence, labels):
    names = {"sex": ("Female", "Male"), "race": ("Non-White", "White"), "age": ("Under 25", "25+")}
    rows = []
    for _, r in labels.iterrows():
        g0, g1 = names[r["attribute"]]
        rows.append([r["dataset"], r["attribute"], f"{g0}: {100 * r['rate_group0']:.1f}\\%",
                     f"{g1}: {100 * r['rate_group1']:.1f}\\%", f"{r['ratio']:.3f}"])
    write_table("labels.tex", "llllc",
                r"Dataset & Attribute & Disadvantaged group & Advantaged group & Ratio \\", rows)

    top3, main, di = [], [], []
    for dataset, attrs in SETTINGS.items():
        for attr in attrs:
            for model in MODELS:
                setting = [f"{dataset.split()[0]}, {attr}", SHORT[model]]
                key = dict(dataset=dataset, attribute=attr, model=model)
                top = pick(influence, **key).groupby("feature")["influence"].mean().nlargest(3).index
                top3.append(setting + [f.replace("_", " ").replace("-", " ") for f in top])
                mean = pick(results, set="test", **key).groupby("method")[
                    ["accuracy", "eq_odds_gap", "disparate_impact"]].mean()
                main.append(setting + [f"{mean.loc[m, 'accuracy']:.3f}" for m in METHODS]
                            + [f"{mean.loc[m, 'eq_odds_gap']:.3f}" for m in METHODS])
                di.append(setting + [f"{mean.loc[m, 'disparate_impact']:.2f}" for m in METHODS])
    write_table("top3.tex", "lllll", r"Dataset, attribute & Model & First & Second & Third \\", top3, 4)
    write_table("accuracy_eo.tex", "llcccccccc",
                r"& & \multicolumn{4}{c}{Accuracy} & \multicolumn{4}{c}{Equalized odds gap} \\"
                "\n" r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}" "\n"
                r"Setting & Model & Base & Rew. & Full & Targ. & Base & Rew. & Full & Targ. \\", main, 4)
    write_table("disparate_impact.tex", "llcccc",
                r"Setting & Model & Baseline & Reweighing & Full repair & Targeted \\", di, 4)


def train_test_table(results):
    """Equalized odds gap on training and test data, averaged over a dataset's settings."""
    mean = results.groupby(["dataset", "method", "set"])["eq_odds_gap"].mean()
    rows = [[method] + [f"{mean[d, method, s]:.3f}" for d in SETTINGS for s in ("train", "test")]
            for method in METHODS]
    write_table("train_test.tex", "lcccc",
                r"& \multicolumn{2}{c}{Adult} & \multicolumn{2}{c}{German Credit} \\"
                "\n" r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}" "\n"
                r"Method & Train & Test & Train & Test \\", rows)


def claims(results, sweep):
    """The three headline counts quoted in the report."""
    test = pick(results, set="test").groupby(["dataset", "attribute", "model", "method"])[
        ["accuracy", "eq_odds_gap"]].mean()
    acc = test["accuracy"].unstack("method")
    print("targeted accuracy >= full repair:", int((acc["Targeted repair"] >= acc["Full repair"]).sum()), "of", len(acc))
    eo = test.loc["Adult", "eq_odds_gap"].unstack("method")
    print("Adult: targeted EO gap < baseline:", int((eo["Targeted repair"] < eo["Baseline"]).sum()), "of", len(eo))
    s = pick(sweep, dataset="Adult")
    s = s.groupby(["attribute", "model", "k", "strategy"])["disparate_impact"].mean().unstack("strategy")
    s = s[(s.index.get_level_values("k") > 0) & (s.index.get_level_values("k") < s.index.get_level_values("k").max())]
    print("Adult sweep: top-k DI > random DI:", int((s["top-k proxies"] > s["random"]).sum()), "of", len(s))


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    results, sweep, influence = read("results.csv"), read("sweep.csv"), read("influence.csv")
    for out, colors in PALETTES.items():
        out.mkdir(parents=True, exist_ok=True)
        figures(results, sweep, influence, out, colors)
    tables(results, sweep, influence, read("label_rates.csv"))
    train_test_table(results)
    claims(results, sweep)


if __name__ == "__main__":
    main()
