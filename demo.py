"""Two synthetic treatment groups: curves, medians, and a log-rank test."""
import random

from survival import kaplan_meier, log_rank_test, median_survival

rng = random.Random(0)


def simulate(hazard_scale, n=120, censor_rate=0.2):
    times, events = [], []
    for _ in range(n):
        duration = rng.expovariate(1 / hazard_scale)
        if rng.random() < censor_rate:
            times.append(round(rng.uniform(0, duration), 1))
            events.append(0)
        else:
            times.append(round(duration, 1))
            events.append(1)
    return times, events


control = simulate(18.0)
treated = simulate(26.0)

print(f"  {'time':>6} {'at risk':>8} {'events':>7} {'censored':>9} {'survival':>9}   (treated group)")
curve = kaplan_meier(*treated)
for step in curve[:6]:
    print(f"  {step['time']:>6.1f} {step['at_risk']:>8} {step['events']:>7} {step['censored']:>9} {step['survival']:>9.3f}")

print()
print(f"median survival: control {median_survival(kaplan_meier(*control))}, treated {median_survival(kaplan_meier(*treated))}")
statistic, p_value = log_rank_test(*control, *treated)
print(f"log-rank chi-square {statistic:.3f}, p {p_value:.4f}")

print()
horizon = 10.0


def censor_at(times, events, cutoff):
    out_times, out_events = [], []
    for time, event in zip(times, events):
        if time > cutoff:
            out_times.append(cutoff)
            out_events.append(0)
        else:
            out_times.append(time)
            out_events.append(event)
    return out_times, out_events


control_cut = censor_at(*control, horizon)
treated_cut = censor_at(*treated, horizon)
lost = sum(1 for event in control_cut[1] if event == 0) + sum(1 for event in treated_cut[1] if event == 0)
statistic, p_value = log_rank_test(*control_cut, *treated_cut)
print(f"the same groups censored at {horizon:.0f}: {lost} of {len(control[0]) + len(treated[0])} observations now end without an event")
print(f"log-rank chi-square {statistic:.3f}, p {p_value:.4f}")
print(f"  median survival with that censoring: control {median_survival(kaplan_meier(*control_cut))}, treated {median_survival(kaplan_meier(*treated_cut))}")
print(f"  at risk at the last event time: {kaplan_meier(*control_cut)[-1]['at_risk']} of {len(control[0])} in the control group")
