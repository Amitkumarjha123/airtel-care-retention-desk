"""Part C, Tasks 1 to 4: describe the resolution times, sample them, and test five claims.

Usage: python part_c_stats.py
Every statistic uses closed tickets, i.e. rows of data/clean/tickets.csv with a resolution time.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from charts import METROS, chart_city_bar, chart_corr_heatmap, chart_resolution_hist

ALPHA = 0.05
PROMISE_HOURS = 24


def describe(hours):
    """Task 1: the main descriptive figures of the resolution time."""
    return pd.DataFrame([
        ("n", len(hours)), ("mean", hours.mean()), ("median", hours.median()), ("std_sample", hours.std(ddof=1)),
        ("std_population", hours.std(ddof=0)), ("skew", hours.skew()), ("q1", hours.quantile(0.25)),
        ("q3", hours.quantile(0.75))], columns=["metric", "value"]).round(4)


def count_outliers(hours):
    """Task 1: how many tickets each outlier rule flags."""
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    rows = [("iqr", k, int((hours > q3 + k * (q3 - q1)).sum())) for k in (1.0, 1.5, 3.0)]
    z = (hours - hours.mean()) / hours.std(ddof=0)
    rows.append(("z_score", 3.0, int((z.abs() > 3).sum())))
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


def compare_samples(closed):
    """Task 2: compare a random, a stratified and a convenience sample with the full population."""
    samples = {
        "srs": closed.sample(400, random_state=7),
        "stratified": closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7),
        "convenience": closed.sort_values(["city", "ticket_id"]).head(400),
    }
    population_share = closed["city"].value_counts(normalize=True)
    rows = []
    for name, sample in samples.items():
        share = sample["city"].value_counts(normalize=True).reindex(population_share.index, fill_value=0)
        rows.append((name, len(sample), abs(sample["resolution_hours"].mean() - closed["resolution_hours"].mean()),
                     (share - population_share).abs().sum() / 2))
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"]).round(4)


def central_limit(values):
    """Task 2: means of 500 samples of 50 are nearly normal even though the tickets are skewed."""
    rng = np.random.default_rng(42)
    means = pd.Series([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    standard_error = values.std() / np.sqrt(50)
    result = {"empirical_sd_of_means": means.std(), "theoretical_se": standard_error,
              "ratio": means.std() / standard_error, "skew_of_means": means.skew(),
              "skew_of_population": pd.Series(values).skew()}
    return {key: round(float(value), 4) for key, value in result.items()}


def t_test(estimate, standard_error, df):
    """Return (t statistic, degrees of freedom, two-sided p-value)."""
    t = estimate / standard_error
    return t, df, 2 * stats.t.sf(abs(t), df)


def hypothesis_tests(closed, agents):
    """Task 3: five tests at the 5% level; t statistics come from their formulas."""
    hours = closed["resolution_hours"].to_numpy()
    t1 = t_test(hours.mean() - PROMISE_HOURS, hours.std(ddof=1) / np.sqrt(len(hours)), len(hours) - 1)

    is_weekday = pd.to_datetime(closed["created_at"]).dt.day_of_week.to_numpy() < 5
    week, weekend = hours[is_weekday], hours[~is_weekday]
    se = np.sqrt(week.var(ddof=1) / len(week) + weekend.var(ddof=1) / len(weekend))
    t2 = t_test(week.mean() - weekend.mean(), se, len(week) + len(weekend) - 2)

    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = t_test(diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff)), len(diff) - 1)

    metro = closed[closed["city"].isin(METROS)]
    f_stat, f_p = stats.f_oneway(*[group["resolution_hours"] for _, group in metro.groupby("city")])
    t4 = (f_stat, len(METROS) - 1, f_p)  # only the between-groups degrees of freedom are reported

    chi2, chi_p, chi_df, _ = stats.chi2_contingency(pd.crosstab(metro["city"], metro["channel"]))
    t5 = (chi2, chi_df, chi_p)

    descriptions = ["one-sample t: mean resolution time against 24 hours",
                    "two-sample t: weekday against weekend tickets",
                    "paired t: hours before minus after training, 30 agents",
                    "one-way ANOVA: mean resolution time in four metro cities",
                    "chi-square: city against channel in four metro cities"]
    rows = []
    for i, (text, (stat, df, p)) in enumerate(zip(descriptions, [t1, t2, t3, t4, t5]), start=1):
        decision = "reject_H0" if p < ALPHA else "fail_to_reject_H0"
        rows.append(("T%d" % i, text, round(float(stat), 4), int(df), float(p), decision))
    return pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"])


def confidence_intervals(closed):
    """Task 4: the 95% interval of the mean resolution time in each metro city."""
    rows = []
    for city in METROS:
        x = closed.loc[closed["city"] == city, "resolution_hours"]
        margin = stats.t.ppf(1 - ALPHA / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        rows.append((city, len(x), x.mean(), x.mean() - margin, x.mean() + margin))
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"]).round(4)


def rejection_rate(values, true_mean, n, studies=2000):
    """Share of simulated studies that reject 'the mean is 24 hours' when it really is true_mean."""
    population = values - values.mean() + true_mean
    rng = np.random.default_rng(11)
    critical = stats.t.ppf(1 - ALPHA / 2, n - 1)
    rejected = 0
    for _ in range(studies):
        sample = rng.choice(population, size=n, replace=True)
        t = (sample.mean() - PROMISE_HOURS) / (sample.std(ddof=1) / np.sqrt(n))
        rejected += abs(t) > critical
    return rejected / studies


def error_rates(values):
    """Task 4: false alarms (true mean 24) and power (true mean 28) at two sample sizes."""
    rows = [(mean, n, rejection_rate(values, mean, n)) for mean, n in [(24, 40), (28, 40), (24, 160), (28, 160)]]
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def chart_messages(tickets, features):
    """Collect the chart titles as text, so the numbers quoted in the README exist in a file."""
    rows = []
    for name, chart, data in [("chart_city_bar", chart_city_bar, tickets),
                              ("chart_resolution_hist", chart_resolution_hist, tickets),
                              ("chart_corr_heatmap", chart_corr_heatmap, features)]:
        fig = chart(data)
        rows.append((name, fig.axes[0].get_title()))
        plt.close(fig)
    return pd.DataFrame(rows, columns=["chart", "title"])


def main():
    """Write every Part C file into outputs/."""
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv")
    agents = pd.read_csv("data/agents.csv")
    closed = tickets[tickets["resolution_hours"].notna()]
    values = closed["resolution_hours"].to_numpy()

    tables = {
        "descriptives": describe(closed["resolution_hours"]),
        "outliers": count_outliers(closed["resolution_hours"]),
        "sampling": compare_samples(closed),
        "hypothesis_tests": hypothesis_tests(closed, agents),
        "confidence_intervals": confidence_intervals(closed),
        "error_rates": error_rates(values),
        "chart_titles": chart_messages(tickets, pd.read_csv("outputs/subscriber_features.csv")),
    }
    for name, table in tables.items():
        table.to_csv("outputs/%s.csv" % name, index=False)
        print("\n%s\n%s" % (name, table.to_string(index=False)))
    clt = central_limit(values)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)
    print("\nclt\n%s" % json.dumps(clt, indent=2))


if __name__ == "__main__":
    main()
