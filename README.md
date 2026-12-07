# Fairness in Machine Learning

CSE 575 (Statistical Machine Learning) final project, Arizona State University, Fall 2026.

**Team:** Anusri Vurity, Neha Rayasam, Lisha Seekal Ramamurthy, Maadhava Subramanian, Aigerim Zhunussova

## Overview

We detect unfairness in classifiers and try to reduce it. Features are ranked by how much shuffling them changes the gap in positive prediction rates between groups, and quantile repair is applied only to the top 3 (**targeted repair**).

## Datasets

| Dataset | Records | Protected attributes |
|---|---|---|
| [Adult Census Income](https://archive.ics.uci.edu/dataset/2/adult) | 48,842 | sex; race (White / non-White) |
| [Statlog German Credit](https://doi.org/10.24432/C5NC77) | 1,000 | sex; age (under 25 / 25 or older) |

## Models and methods

- Classifiers: logistic regression and Naive Bayes (Gaussian for numerical, multinomial for categorical features). Protected attributes are removed from the inputs.
- Methods: baseline, reweighing, full quantile repair, targeted repair (top 3 proxy features).
- Evaluation: 8 settings, each averaged over 10 random train/test splits.

## Metrics

Accuracy, disparate impact ratio, selection rate gap, equalized odds gap.

## Files

```
report/main.tex      report source
report/figures/      grayscale result figures used by the report
```

The experiment code and results CSV files are not in this repository yet.

## Building the report

```
cd report
pdflatex main.tex
pdflatex main.tex
```
