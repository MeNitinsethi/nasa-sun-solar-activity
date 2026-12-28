# Sun and Solar Activity Forecasting

An original Unwrapping AI teaching project about forecasting a changing Sun:
predicting next week's activity level, and estimating the risk of a flare
tomorrow.

> **Important:** every number in this project comes from a synthetic
> simulation written for this project (`src/simulate.py`). No real NASA,
> NOAA, or any other third-party solar data is used, downloaded, or copied.
> The results show how the methods behave on simulated data. They are not
> measurements of the real Sun and must not be used for any real-world
> space-weather decision.

## The story

The Sun is not constant. Over roughly eleven years it moves between quiet
periods, with few sunspots, and active periods, with many sunspots and more
flares. On shorter timescales, active regions rotate into and out of view,
so activity also has a rhythm of about 27 days. Solar-wind speed tends to
rise when activity is high.

That gives us two natural forecasting questions:

1. **How active will the Sun be next week?** A regression problem: predict
   a number.
2. **Will there be a flare tomorrow?** A classification problem: predict a
   rare yes/no event. Most days the answer is no, which makes this problem
   trickier than it first looks.

This project simulates 33 years of daily solar activity (three full
11-year cycles), then answers both questions with models written from
scratch using only NumPy.

## What the simulation contains

Each simulated day has:

- **Activity**: a sunspot-like count, always zero or above. It combines an
  approximately 11-year cycle, a 27-day rhythm, a slower ~150-day wobble, a
  persistent component (active spells last for days), and daily noise.
- **Solar-wind speed** in km/s (synthetic): faster when activity is high,
  with its own 27-day rhythm, persistent spells, and noise.
- **Flare event**: 1 if a flare occurs that day, else 0. The probability of
  a flare rises with activity, and a hidden persistent "burstiness"
  component makes flares cluster in spells. The models never see that hidden
  component, so the classification task cannot be solved perfectly.

With the fixed seed (42), the simulation produces 12,045 days, mean
activity 73.50, maximum activity 225.22, mean solar-wind speed
411.67 km/s, and 954 flare days — a flare base rate of 7.92% of days.

## Input to output

For each day `t`, the models may use only information from day `t` and
earlier. The 18 input features are:

- activity today, and 1, 6, 13, and 27 days ago (lag features);
- mean activity over the last 7, 28, and 90 days (rolling features);
- the standard deviation of activity over the last 28 days, and the recent
  7-day trend;
- solar-wind speed today and its 7-day mean;
- the number of flare days in the last 7 and last 28 days;
- sine/cosine features for the 11-year cycle and the 27-day rhythm, which
  tell the model where we are in each cycle.

The outputs are:

- **Task 1 (regression):** the predicted mean activity over the next
  7 days, `t+1` to `t+7`. Model: ridge regression, implemented in NumPy
  with a closed-form solution and standardised features.
- **Task 2 (classification):** a risk score for a flare on day `t+1`.
  Model: logistic regression, implemented from scratch with gradient
  descent and balanced class weights (explained below). A day is flagged
  when the score reaches a chosen threshold.

## Honest evaluation: time-based split, no shuffling

Forecasting must be tested the way it would be used: train on the past,
test on the future. The rows are split chronologically — first 70% for
training (8,356 rows), next 15% for validation (1,785 rows), final 15% for
testing (1,793 rows, simulated days 10245 to 12037). Seven rows are purged
at each boundary so a training row's 7-day-ahead target cannot overlap the
next split. Rows are never shuffled: shuffling would leak future
information into training and flatter the scores.

The validation period is used to choose the ridge penalty strength and the
flare decision threshold. The test period is touched only for the final
reported numbers.

## Measured results (actual run, seed 42)

All numbers below come from `outputs/metrics.json`, produced by running
`python3 -m src.evaluate`. Re-running reproduces them exactly.

### Task 1: next-7-day mean activity

The ridge penalty was chosen on validation RMSE from candidates
0.1, 1, 10, 100, and 1000; alpha = 10 won (validation RMSE 9.6647). On the
test period, where the true next-7-day mean activity averaged 64.70 with a
standard deviation of 51.44:

| Method | Test RMSE | Test MAE |
| --- | ---: | ---: |
| Ridge regression | 8.9574 | 7.0457 |
| Persistence baseline (next week = last 7 days' mean) | 11.6670 | 8.9454 |
| Seasonal-naive baseline (next week = same week one 27-day rotation ago) | 17.7220 | 14.2568 |

In plain words: the ridge model's typical error is about 7 activity units
(MAE), and its RMSE is 23.22% lower than simply assuming next week looks
like last week. Persistence is a strong baseline here because activity is
persistent — active spells last. The seasonal-naive baseline does poorly
because activity changes a lot over 27 days when the cycle is rising or
falling, so "same as one rotation ago" is often stale.

The largest standardised ridge coefficients were for today's activity
(26.8239), activity one day ago (8.8191), the cycle cosine (-8.6749), the
90-day mean activity (6.2491), the 28-day mean (6.0856), and the 7-day
mean (3.7654). Because these features overlap heavily, treat the individual
values as "recent and longer-run activity both matter", not as precise
physical effects.

### Task 2: flare tomorrow, and the class-imbalance problem

Flare days are rare: the base rate is 7.77% in training, 9.80% in
validation, and 7.08% in the test period (127 of 1,793 test days). This
imbalance breaks naive thinking about accuracy: a model that always says
"no flare" is 92.92% accurate on the test period while catching exactly
zero flares (recall 0, F1 0). Accuracy alone would call that useless model
excellent.

Two defences are used:

1. **Balanced class weights** during training, so each flare day counts
   much more than each quiet day and the model cannot ignore the rare
   class. A side effect: the output scores are shifted upward and are
   **not calibrated probabilities** — a score of 0.64 does not mean a 64%
   chance of a flare. Treat the score as a ranking of risk, and use a
   threshold to make decisions.
2. **Threshold chosen on validation data** to maximise F1, then frozen
   before testing. The chosen threshold was 0.6405 (validation F1 0.3058).

Test results at that frozen threshold:

| Metric | Value |
| --- | ---: |
| Precision | 0.2000 |
| Recall | 0.4488 |
| F1 | 0.2767 |
| Accuracy | 0.8338 |
| Confusion counts | 57 true positives, 228 false positives, 1,438 true negatives, 70 false negatives |
| Days flagged | 285 of 1,793 |

In plain words: when the model raises a flare alarm, it is right about
1 time in 5 (precision 0.2000, against a base rate of 7.08%), and it
catches about 45% of the flare days (recall 0.4488). That is a real but
modest signal — useful for ranking risky days, nowhere near a reliable
alarm. For comparison, the default threshold of 0.5 flags more days and
trades precision for recall: precision 0.1498, recall 0.6299, F1 0.2421.
Which trade-off is better depends on the cost of a missed flare versus a
false alarm; F1 is only one possible answer.

### Precision-recall analysis

Because positives are rare, the precision-recall curve is more informative
than accuracy. The model's average precision on the test period is 0.2184.
A random ranking would score about the base rate, 0.0708, so the model
ranks flare days roughly three times better than chance — while still
being wrong most of the time it alarms, which is the honest picture for a
rare, partly random event.

Selected points from the test precision-recall curve (descriptive only;
the operating threshold above was chosen on validation, not from this
table):

| Recall reached | Threshold | Precision at that point |
| ---: | ---: | ---: |
| 0.2047 | 0.7605 | 0.2708 |
| 0.4016 | 0.6831 | 0.2440 |
| 0.6063 | 0.5243 | 0.1559 |
| 0.8031 | 0.3494 | 0.1206 |

Reading the table: to catch about 80% of flare days, you must accept that
only about 12% of alarms are correct. There is no threshold that gives
both high precision and high recall in this simulation, because much of
the flare randomness is genuinely unpredictable from the features.

## How to run

Requirements: Python 3.12 and NumPy (see `requirements.txt`). No other
packages, and no network access is needed.

From this project folder:

```bash
python3 -m src.evaluate
```

This regenerates `outputs/metrics.json` and prints the headline results.

Run the tests (21 tests covering the simulation, feature leakage rules,
both models, the metrics, and an end-to-end check):

```bash
python3 -m unittest discover -s tests -v
```

## Project structure

```text
04-sun-solar-activity/
├── README.md
├── requirements.txt
├── outputs/
│   └── metrics.json        # measured results from the seeded run
├── src/
│   ├── simulate.py         # synthetic Sun: cycle, rhythms, wind, flares
│   ├── features.py         # lag/rolling/cycle features, targets, split
│   ├── models.py           # ridge + logistic regression from scratch
│   ├── metrics.py          # RMSE/MAE, precision/recall/F1, PR curve
│   └── evaluate.py         # runs both tasks, writes metrics.json
└── tests/
    └── test_project.py
```

## Honest limits

- **Synthetic data only.** The simulation is a teaching model with
  hand-chosen equations. Nothing here is fitted to, or validated against,
  the real Sun.
- **The simulated cycle is regular; the real Sun is not.** Here the cycle
  is exactly 11 years, identical every time, and the models are even given
  the exact cycle phase as a feature. Real solar cycles vary in length,
  height, and shape, and their phase is not known exactly in advance. That
  regularity makes Task 1 easier than the real problem.
- **Simplified physics.** There are no individual active regions, magnetic
  field measurements, flare size classes, or coronal mass ejections. Real
  flare forecasting uses far richer observations and is still hard.
- **One seed, one test period.** Results depend on which stretch of the
  cycle lands in the test years. A test period covering a deep solar
  minimum would contain very few flares and very different scores. Trying
  other seeds (change `SEED` in `src/evaluate.py`) is a good exercise.
- **Scores are not calibrated probabilities**, because of the balanced
  class weights. Calibration would be needed before quoting a probability.
- **Linear models only.** Ridge and logistic regression are deliberately
  simple and interpretable baselines. They cannot capture interactions,
  for example a flare risk that depends on activity *and* recent flares
  together in a non-additive way.

## What this project teaches

- Build features that respect time: lags, rolling windows, and cycle
  phase, using only the past.
- Split by time, purge boundary rows, and never shuffle a forecasting
  problem.
- Always compare against simple baselines (persistence, seasonal-naive)
  before celebrating a model.
- Handle rare events with class weights, a validation-chosen threshold,
  and precision/recall instead of accuracy.
- Report modest results honestly: beating a baseline by 23% on RMSE, and
  ranking flare risk about three times better than chance, are real
  findings — and so is the fact that most flare alarms are false.
