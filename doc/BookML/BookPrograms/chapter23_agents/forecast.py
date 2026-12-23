"""Measured, extrapolated, assumed: a forecast with a known truth.

Claims about future agents mix four kinds of statements: what was measured,
what is extrapolated from it, what is assumed in the extrapolation, and what
is a judgment of value.  This program separates the first three on data
whose future we know, because we made it.

A synthetic index follows a logistic curve with ceiling 1000 and an
inflection point at year 8. Quarterly observations have independent
Gaussian noise with standard deviation 0.15 in log space. The first
five years give 21 observations. Fit an exponential by regression on log c.
For each admissible ceiling K fit a line to log(c / (K - c)) and rank
the fitted logistic curves by RMS residual in log c.

In the seeded example, year 10 forecasts are 8492 for the exponential and
8420 for the best logistic grid fit. Allowing 10% more RMS residual admits
a ceiling near 200 and a forecast of 196. This is a sensitivity analysis.
The exponential doubling-time bootstrap interval and forecast percentiles
over 200 simulated data sets measure different sources of variation.

Run:  python forecast.py     (prints the numbers for the chapter and slides)
"""
import numpy as np

CEILING, RATE, TURN = 1000.0, np.log(2) / 0.6, 8.0      # the truth: ceiling, growth rate, year of the turning point
NOISE = 0.15                                            # of log c, in one measurement
CEILINGS = np.geomspace(1.0, 1e6, 241)                  # candidate ceilings for the logistic fit


def truth(t):
    return CEILING / (1 + np.exp(-RATE * (t - TURN)))


def measure(years=5.0, seed=0):
    """Quarterly measurements up to `years`: (t, c)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, years + 1e-9, 0.25)
    return t, truth(t) * np.exp(NOISE * rng.standard_normal(len(t)))


def fit_exponential(t, c):
    """Least squares on log c.  Returns (a, r) and the RMS residual."""
    r, a = np.polyfit(t, np.log(c), 1)
    return (a, r), float(np.sqrt(np.mean((np.log(c) - a - r * t)**2)))


def fit_logistic(t, c, ceilings=CEILINGS):
    """Fit a line to log(c / (K - c)) for each admissible ceiling K.
    Rank these fits by RMS residual in log c. Return the winning
    (K, r, t0), its score and all scores, with infinity for invalid K."""
    t, c, ceilings = (np.asarray(values, dtype=float) for values in (t, c, ceilings))
    if (c.ndim != 1 or t.shape != c.shape or c.size < 2 or not np.all(np.isfinite(t))
            or np.ptp(t) == 0 or not np.all(np.isfinite(c)) or np.any(c <= 0) or ceilings.ndim != 1):
        raise ValueError("expected distinct times, positive observations and a ceiling grid")
    profile, best = np.full(len(ceilings), np.inf), None
    for k, K in enumerate(ceilings):
        if not np.isfinite(K) or K <= 1.02 * c.max():
            continue
        r, intercept = np.polyfit(t, np.log(c / (K - c)), 1)
        if not np.isfinite(r) or r <= 0:
            continue
        log_prediction = np.log(K) - np.logaddexp(0, -(intercept + r * t))
        profile[k] = np.sqrt(np.mean((np.log(c) - log_prediction)**2))
        if best is None or profile[k] < best[1]:
            best = ((K, r, -intercept / r), profile[k])
    if best is None:
        raise ValueError("no increasing fit with a finite ceiling above 1.02 * max(c)")
    return best[0], float(best[1]), profile


def exponential(parameters, t):
    return np.exp(parameters[0] + parameters[1] * t)


def logistic(parameters, t):
    K, r, t0 = parameters
    return K / (1 + np.exp(-r * (t - t0)))


def doubling_interval(t, c, resamples=2000, seed=1):
    """The doubling time of the exponential fit in months, with a 95%
    interval from resampling the measurements."""
    rng = np.random.default_rng(seed)
    times = []
    for _ in range(resamples):
        pick = rng.integers(0, len(t), len(t))
        if np.ptp(t[pick]) > 0:
            times.append(12 * np.log(2) / np.polyfit(t[pick], np.log(c[pick]), 1)[0])
    return 12 * np.log(2) / fit_exponential(t, c)[0][1], np.percentile(times, [2.5, 97.5])


def compatible_ceilings(profile, best, slack=1.1, ceilings=CEILINGS):
    """Smallest and largest grid values passing a heuristic RMS cutoff."""
    profile, ceilings = np.asarray(profile), np.asarray(ceilings)
    if profile.shape != ceilings.shape or not np.isfinite(best) or not np.isfinite(slack) or slack < 1:
        raise ValueError("expected aligned scores and ceilings, finite best score and slack >= 1")
    ok = ceilings[np.isfinite(profile) & (profile <= slack * best)]
    if not ok.size:
        raise ValueError("no ceiling meets the residual cutoff")
    return float(ok.min()), float(ok.max())


def forecasts(horizon=10.0, cutoffs=(4, 5, 6, 7, 8, 9), seeds=200):
    """The forecast for `horizon` made with data up to each cutoff: median
    and the central 90% over many data sets, for both models.
    Returns {model: array [cutoff, 3]}."""
    out = {"exponential": [], "logistic": []}
    for years in cutoffs:
        e, l = [], []
        for seed in range(seeds):
            t, c = measure(years, seed)
            e.append(exponential(fit_exponential(t, c)[0], horizon))
            l.append(logistic(fit_logistic(t, c)[0], horizon))
        out["exponential"].append(np.percentile(e, [5, 50, 95]))
        out["logistic"].append(np.percentile(l, [5, 50, 95]))
    return {name: np.array(rows) for name, rows in out.items()}


if __name__ == "__main__":
    t, c = measure()
    line, error_line = fit_exponential(t, c)
    curve, error_curve, profile = fit_logistic(t, c)
    print(f"Five years of data ({len(t)} measurements, noise {NOISE}): the index grows from {c[0]:.2f} to {c[-1]:.1f}")
    print(f"RMS residual in log c: exponential {error_line:.3f}, logistic {error_curve:.3f}")
    doubling, interval = doubling_interval(t, c)
    print(f"Doubling time of the exponential: {doubling:.1f} months, 95% interval {interval[0]:.1f} to {interval[1]:.1f} "
          f"(the truth at the start: {12 * np.log(2) / RATE:.1f})")
    low, high = compatible_ceilings(profile, error_curve)
    print(f"Best ceiling {curve[0]:.0f}; ceilings which fit within 10% of the best residual: {low:.0f} to {high:.0f} "
          f"(the largest tried is {CEILINGS[-1]:.0f}); the truth is {CEILING:.0f}")
    print("Forecasts: year, truth, exponential, logistic with the best ceiling, with the smallest compatible ceiling")
    small = fit_logistic(t, c, np.array([low]))[0]
    for year in (6, 8, 10, 12):
        print(f"  {year:2d}  {truth(year):8.1f}  {exponential(line, year):10.1f}  {logistic(curve, year):10.1f}  "
              f"{logistic(small, year):8.1f}")
    table = forecasts()
    print(f"The forecast for year 10 (truth {truth(10.0):.0f}) against the year in which it is made: median (5% to 95%)")
    for k, years in enumerate((4, 5, 6, 7, 8, 9)):
        e, l = table["exponential"][k], table["logistic"][k]
        print(f"  {years}: exponential {e[1]:9.0f} ({e[0]:.0f} to {e[2]:.0f})   logistic {l[1]:9.0f} ({l[0]:.0f} to {l[2]:.0f})")
