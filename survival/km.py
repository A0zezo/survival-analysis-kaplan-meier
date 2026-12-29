"""Kaplan-Meier survival curves and the log-rank test.

At each event time the estimator multiplies the current survival by (1 - deaths / at risk), where "at
risk" counts everyone who has neither had the event nor been censored before that time. Censored
observations leave the risk set without changing the estimate, which is the whole point of the method:
they contribute time, not an event. The log-rank test compares observed against expected events in one
group at every event time and turns the accumulated difference into a chi-square with one degree of
freedom.
"""
from __future__ import annotations

import math


def _check(times, events):
    durations = [float(value) for value in times]
    flags = [int(value) for value in events]
    if len(durations) != len(flags):
        raise ValueError("times and events must be the same length")
    if not durations:
        raise ValueError("no observations")
    if any(value < 0 for value in durations):
        raise ValueError("times must be non-negative")
    if any(flag not in (0, 1) for flag in flags):
        raise ValueError("events must be 1 for an event and 0 for censoring")
    return durations, flags


def kaplan_meier(times, events):
    durations, flags = _check(times, events)
    pairs = sorted(zip(durations, flags))
    at_risk = len(pairs)
    survival = 1.0
    curve = []
    index = 0
    while index < len(pairs):
        time = pairs[index][0]
        deaths = 0
        censored = 0
        while index < len(pairs) and pairs[index][0] == time:
            if pairs[index][1]:
                deaths += 1
            else:
                censored += 1
            index += 1
        if deaths:
            survival *= 1 - deaths / at_risk
        curve.append({
            "time": time,
            "at_risk": at_risk,
            "events": deaths,
            "censored": censored,
            "survival": survival,
        })
        at_risk -= deaths + censored
    return curve


def median_survival(curve):
    for step in curve:
        if step["survival"] <= 0.5:
            return step["time"]
    return None


def log_rank_test(times_a, events_a, times_b, events_b):
    durations_a, flags_a = _check(times_a, events_a)
    durations_b, flags_b = _check(times_b, events_b)
    times = sorted(set(durations_a) | set(durations_b))
    observed_a = 0.0
    expected_a = 0.0
    variance = 0.0
    for time in times:
        at_risk_a = sum(1 for duration in durations_a if duration >= time)
        at_risk_b = sum(1 for duration in durations_b if duration >= time)
        at_risk = at_risk_a + at_risk_b
        deaths_a = sum(1 for duration, flag in zip(durations_a, flags_a) if duration == time and flag)
        deaths_b = sum(1 for duration, flag in zip(durations_b, flags_b) if duration == time and flag)
        deaths = deaths_a + deaths_b
        if deaths == 0 or at_risk < 2:
            continue
        observed_a += deaths_a
        expected_a += deaths * at_risk_a / at_risk
        variance += deaths * (at_risk_a / at_risk) * (1 - at_risk_a / at_risk) * (at_risk - deaths) / (at_risk - 1)
    if variance <= 0:
        return 0.0, 1.0
    statistic = (observed_a - expected_a) ** 2 / variance
    p_value = math.erfc(math.sqrt(statistic / 2))
    return statistic, p_value
