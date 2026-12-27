"""Part C, Task 5: three chart functions. Each returns a matplotlib Figure and never saves a file."""
import matplotlib

matplotlib.use("Agg")  # draw in memory; no window and no display needed
import matplotlib.pyplot as plt
import seaborn as sns

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Bar chart of the mean resolution hours in the four metro cities, slowest first."""
    means = (tickets[tickets["city"].isin(METROS)].groupby("city")["resolution_hours"].mean()
             .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(means.index, means.to_numpy(), color="#4C72B0")
    ax.bar_label(bars, fmt="%.1f")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest at %.1f hours; %s is fastest at %.1f"
                 % (means.index[0], means.iloc[0], means.index[-1], means.iloc[-1]))
    return fig


def chart_resolution_hist(tickets):
    """Histogram of the resolution hours of all closed tickets, with the median marked."""
    hours = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hours, bins=40, color="#4C72B0", edgecolor="white")
    ax.axvline(hours.median(), color="black", linestyle="--")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Closed tickets")
    ax.set_title("Half of the tickets close within %.1f hours, but a slow tail lifts the mean to %.1f"
                 % (hours.median(), hours.mean()))
    return fig


def chart_corr_heatmap(features):
    """Heatmap of the correlations between the numeric columns of the feature table."""
    corr = features.select_dtypes("number").corr()
    with_churn = corr["churned"].drop("churned")
    top = with_churn.abs().idxmax()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", ax=ax)
    ax.set_title("%s moves most with churn (r = %.2f)" % (top, with_churn[top]))
    return fig
