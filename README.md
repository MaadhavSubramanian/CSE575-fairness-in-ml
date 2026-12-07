# Fairness in Machine Learning

CSE 575 (Statistical Machine Learning) final project, Arizona State University, Fall 2026.

**Team:** Anusri Vurity, Neha Rayasam, Lisha Seekal Ramamurthy, Maadhava Subramanian, Aigerim Zhunussova

## Overview

We detect unfairness in classifiers and try to reduce it. Features are ranked by how much shuffling them changes the gap in positive prediction rates between groups, and quantile repair is applied only to the top 3 (**targeted repair**).

## Datasets

Both are downloaded from OpenML (`adult` version 2, `credit-g` version 1) on the first run.

| Dataset | Records | Protected attributes |
|---|---|---|
| [Adult Census Income](https://archive.ics.uci.edu/dataset/2/adult) | 48,842 | sex; race (White / non-White) |
| [Statlog German Credit](https://doi.org/10.24432/C5NC77) | 1,000 | sex; age (under 25 / 25 or older) |

## Models and methods

- Classifiers: logistic regression and Naive Bayes (Gaussian for numerical, multinomial for categorical features). Protected attributes are removed from the inputs.
- Methods: baseline, reweighing, full quantile repair, targeted repair (top 3 proxy features).
- Evaluation: 8 settings, each averaged over 10 random stratified 70/30 train/test splits.

## Metrics

Accuracy, disparate impact ratio, selection rate gap, equalized odds gap.

## Headline results

- Targeted repair is at least as accurate as full repair in 7 of 8 settings.
- On Adult, targeted repair lowers the equalized odds gap below the baseline in 2 of 4 settings.
- On Adult, repairing the top-ranked features beats repairing random features (disparate impact) at 38 of 44 points.
- No method is best everywhere, and German Credit differences are within the variation between splits.

## Files

```
experiment.py          data loading, mitigation methods, models, metrics, experiment loop
make_figures.py        builds figures and LaTeX tables from the CSV files
test_experiment.py     sanity checks on synthetic data
requirements.txt       pinned library versions
results/results.csv    one row per split, method and train/test set
results/summary.csv    mean and standard deviation of results.csv
results/sweep.csv      repair sweep over the number of repaired features
results/influence.csv  feature influence scores per split
results/label_rates.csv  favorable-label rate per group
figures/               color figures
report/main.tex        report source
report/figures/        grayscale figures used by the report
report/tables/         generated LaTeX tables
```

## How to run

```
pip install numpy pandas scikit-learn matplotlib
python test_experiment.py
python experiment.py
python make_figures.py
```

`pip install -r requirements.txt` installs the exact versions used. `experiment.py` takes several minutes.

To build the report:

```
cd report
pdflatex main.tex
pdflatex main.tex
```
