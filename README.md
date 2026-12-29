# survival-analysis-kaplan-meier

Kaplan-Meier survival curves and the log-rank test. At each event time the estimate multiplies the current
survival by `1 - deaths / at risk`, where "at risk" counts everyone who has neither had the event nor been
censored before that time. Censored observations leave the risk set without changing the estimate, which is
the point of the method: they contribute time, not an event. The log-rank test compares observed against
expected events in one group at every event time and turns the accumulated difference into a chi-square
with one degree of freedom.

## Layout

```
survival/km.py       kaplan_meier, median_survival, log_rank_test
tests/test_km.py     a hand-computed curve, censoring, medians, identical and separated groups, errors
demo.py              two synthetic treatment groups, then the same groups censored at ten months
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
    time  at risk  events  censored  survival   (treated group)
     0.3      120       1         1     0.992
     0.6      118       1         0     0.983
     0.8      117       1         1     0.975
     0.9      115       0         1     0.975
     1.0      114       1         0     0.966
     1.3      113       0         3     0.966

median survival: control 15.9, treated 18.0
log-rank chi-square 6.876, p 0.0087

the same groups censored at 10: 178 of 240 observations now end without an event
log-rank chi-square 4.277, p 0.0386
  median survival with that censoring: control None, treated None
  at risk at the last event time: 65 of 120 in the control group
```

Tests:

```
......                                                                   [100%]
6 passed in 0.01s
```

## What the numbers say

- The hand-computed case pins the arithmetic: four observations with one censoring give survival steps of
  0.75, 0.50, 0.50 (the censored one changes nothing) and 0.00, with at-risk counts 4, 3, 2, 1.
- The two synthetic groups differ: median survival 15.9 against 18.0 and a log-rank p of 0.0087, which is
  the expected result when one group's mean survival is 18 and the other's is 26.
- Censoring at ten months turns 178 of 240 observations into censored ones and weakens the evidence: p rises
  to 0.0386. The medians become undefined (`None`) because neither curve drops to 0.5 inside the observed
  window, which is the honest answer rather than a guess.
- With identical groups the statistic is exactly 0 and p is 1, and the test asserts that.

## Limits

- Kaplan-Meier assumes independent censoring. If censoring is informative (patients leave because they got
  worse), the curve is biased and no amount of arithmetic fixes it.
- No confidence bands. Greenwood's formula for the standard error is not implemented, so the curves come
  without intervals.
- The log-rank test assumes proportional hazards. It can be significant for crossing curves, where the
  hazard ratio is not a useful summary anyway.
- Two groups only, and no stratification. More than two groups needs the k-sample version with k-1 degrees
  of freedom.
- `median_survival` returns `None` when the curve never reaches 0.5, and the demo shows a case where that
  happens after heavy censoring.
