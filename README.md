# Gold recovery: can it be predicted from the ore and the equipment readings?

A plant pulls gold out of ore in stages, and some hours go much better than others. This project tries to predict the share of the gold that is recovered in each hour, using only what is known about the ore going in and the state of the equipment.

**Result: only a little, and not in every period.** The measure is the final sMAPE, an average error in percent, where lower is better. The comparison is a constant that always predicts the median of the training data.

- **Across all 5,290 test hours with a known recovery,** the chosen models have an error of 8.95% against 9.56% for the constant, about 6.4% less.
- **On the 5,136 hours of normal running,** it is 6.74% against 7.41%, about 9.1% less. The 154 hours left out can only be identified from measurements made afterwards, so this is not the result to expect on every hour as it comes in.
- **Almost all of that gain comes from one of the two test periods.** In September to December 2016 the models did no better than the constant. In the same months of 2017 they were clearly better. I checked this after the course project ([details](#the-two-test-periods-separately-added-after-the-course-project)).

This is coursework: the Sprint 10 project (Integrated Project 2) of TripleTen's Data Scientist program. The brief, the metric and the data come from the course. Its scenario is a prototype for Zyfra, a company that makes software for heavy industry. This is an exercise, not work done for the company.

**Notebook:** [gold-recovery-prediction.ipynb](gold-recovery-prediction.ipynb)

## The result (course project)

Two values are predicted for every hour: the *rougher recovery*, the share of the gold recovered after the first stage (flotation), and the *final recovery*, the share recovered after two more cleaning stages. The final sMAPE counts the first with 25% and the second with 75%.

| sMAPE on the test set | Hours | Prediction | Rougher recovery | Final recovery | **Final sMAPE** | Error reduction |
|---|---|---|---|---|---|---|
| All hours with both targets | 5,290 | chosen models | 8.18% | 9.20% | **8.95%** | 6.4% |
| | | constant | 8.67% | 9.86% | **9.56%** | |
| Normal running hours | 5,136 | chosen models | 4.48% | 7.49% | **6.74%** | 9.1% |
| | | constant | 4.96% | 8.23% | **7.41%** | |

The models are 0.62 points better than the constant on all hours and 0.67 points better on normal running hours. They are a first estimate and a baseline for better models. They are not good enough to control the plant or to say which settings waste gold.

**Why there are two scores.** In 154 test hours, the substances measured at one of the stages add up to less than 1%. Either the plant had stopped or a measurement is missing. Those hours can only be recognized from readings taken afterwards, so nobody could set them aside at the time of the prediction. The score on normal running hours leaves them out. The score on all hours includes them, and in 136 of them at least one of the two recoveries is 0, which costs the maximum error of 200% for any prediction above 0.

## The two test periods separately (added after the course project)

The test set covers two separate periods. This check averages the errors of the final test per period. The models, the constant and the test hours are the same, nothing was trained or selected again, and the findings weren't used to change the choice of models.

| Test hours | Period | Hours | Models | Constant | Difference, points | Error reduction |
|---|---|---|---|---|---|---|
| All with both targets | Sep to Dec 2016 | 2,620 | 8.83% | 8.78% | -0.06 | -0.6% |
| | Sep to Dec 2017 | 2,670 | 9.06% | 10.33% | 1.28 | 12.3% |
| Normal running | Sep to Dec 2016 | 2,532 | 6.83% | 6.85% | 0.02 | 0.3% |
| | Sep to Dec 2017 | 2,604 | 6.65% | 7.96% | 1.31 | 16.5% |

A positive difference means the models are better. Differences are calculated from unrounded scores, so they can be 0.01 off the rounded columns.

Added up hour by hour, 98.6% of the gain on normal running hours comes from 2017. On all hours the models were slightly worse than the constant in 2016, so 2017 accounts for more than the whole gain.

This lowers the confidence the overall scores can give. The 9.1% is an average of one period with a clear gain and one with practically none, not an improvement to expect in each period. Cross-validation didn't warn of it: there, the chosen models were ahead of the constant in all five blocks. Two periods are too few to say which one is typical, and this check doesn't show why they differ. Before anyone relied on the models, they would have to be compared with the constant on several more periods, ideally later than all the training data.

## The process

![Histograms of the gold concentration in four materials: raw feed, rougher concentrate, after the first cleaning and final concentrate. Each stage has its own peak, further to the right than the one before](charts/01-gold-by-stage.png)

The median share of gold rises from 7.4% in the ore to 19.6% after flotation, 32.6% after the first cleaning and 44.5% in the final concentrate. The bar at the left edge counts the hours with less than 1% gold. Most of them have exactly 0, the others a small amount.

## How the models were chosen

- **19 models and a constant for each target:** linear regression, decision trees with a depth of 1 to 12, and random forests of 50 trees with a depth of 2 to 12 in steps of 2.
- **The rule was fixed before any result:** for each target, the lowest average sMAPE in blocked cross-validation on the training data.
- **One chosen model per target was tested once:** linear regression for the rougher recovery and a random forest with a depth of 2 for the final recovery. Both were trained again on all 13,005 cleaned training hours first. The test set had no part in choosing them.

### Blocked cross-validation in chronological order

The training hours are cut into five blocks of 2,601 hours, in chronological order and without shuffling. Each block is predicted once by a model trained on the other four, and the five scores are averaged.

The order matters because one hour looks almost like the next. With shuffled rows, a model could look up the hour beside the one it has to predict, and its score would be too good. A block can still be predicted by a model that has learned from later months. That fits this test set, whose months lie between the training months, but it means that neither the cross-validation nor the test shows how well the models would forecast a future period.

| Average sMAPE over the five blocks | Rougher recovery | Final recovery |
|---|---|---|
| Constant | 7.70% | 10.12% |
| Linear regression | **6.42%** | 10.71% |
| Best decision tree | 6.65% (depth 4) | 9.05% (depth 2) |
| Best random forest | 6.47% (depth 4) | **8.83%** (depth 2) |

![Average cross-validation error for the final recovery by maximum depth. The random forest is lowest at a depth of 2 and stays below the constant at every depth. Decision trees are worse than the constant from a depth of 5 on. Linear regression is worse than the constant too](charts/17-cross-validation-final-recovery.png)

For the final recovery, which carries 75% of the score, the simplest forest did best. Deep trees learn details of the training months that don't repeat in other months, so they end up far worse than the constant. Linear regression falls behind it too.

### Why the rougher model gets only 22 features

Both the training and the test set have the same 52 readings of the ore and the equipment. The model for the final recovery, which comes at the end of the process, uses all of them. The model for the rougher recovery uses only the 22 from flotation. Cleaning happens after flotation, so the readings from the cleaning stages come too late to predict its result.

Another 34 columns exist in the training data but not in the test set: concentrations in the products and leftovers, the recoveries themselves, and ratios calculated from the measurements. They describe the outcome, so no model uses them.

## What was added after the course project

Sections 1 to 4 of the notebook are the project as submitted, with the same analysis code, results and choice of models. This copy differs in four ways:

- **Section 5.1 is new:** the test scores for the two periods separately.
- **Two rounded differences are corrected.** The improvement in cross-validation is 1.29 points instead of 1.28, and the one on all test hours is 0.62 instead of 0.61. The course version subtracted scores that were already rounded.
- **A few sentences are worded more exactly:** the bar at the left edge of the histograms, the stopped hours, the missing tails and the name of the cross-validation. Section 5.2 lists every correction.
- **Setup:** a setting for the data folder and a common chart style, in the cells with the imports. The numbers in the charts are unchanged.

## Limits

- **The improvement is small and uneven.** It shrank from 1.29 points in cross-validation to 0.67 on the normal running hours of the test set, and almost all of that comes from 2017. The test score is lower than the cross-validation score (8.23%) because the test months were easier: the constant improved even more.
- **The score of 6.74% holds for normal running hours only.** The models give no warning that the plant is about to stop.
- **The choices were close.** Linear regression beat the best forest by 0.05 points on the rougher recovery, and the forest was ahead in three of the five blocks. For the final recovery, the winner has the smallest forest depth that was tried.
- **The recovery changed over the years.** The median rougher recovery rose from 80.3% in 2016 to 91.0% in 2018, so a new period after August 2018 could be harder to predict than this test set.
- **Some data was filled or removed.** Gaps of up to 24 hours were filled with the last earlier reading. Final tails (the leftovers) at or near zero were treated as missing measurements, which only the plant could confirm.

## Data

Three files from the TripleTen course, not included in this repository. Each has one row per hour. Together they run from January 2016 to August 2018.

| File | Hours | Columns | Used for |
|---|---|---|---|
| `gold_recovery_train.csv` | 16,860 | 87 | training and cross-validation |
| `gold_recovery_test.csv` | 5,856 | 53 | the final test (it comes without the two targets) |
| `gold_recovery_full.csv` | 22,716 | 87 | the targets of the test hours and the concentrations that show which of them are abnormal, looked up by date |

## Run it

The notebook looks for the data in `/datasets` (the course platform), then in a `data/` folder next to the notebook. Setting the `DATA_DIR` environment variable overrides both. All three files are needed.

```
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook gold-recovery-prediction.ipynb
```

`requirements.txt` pins the versions the notebook was last run with, on Python 3.9. A full run takes about six minutes, almost all of it in the cross-validation cell.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter
