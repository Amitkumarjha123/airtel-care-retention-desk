"""Part C, Task 5: check the properties of the three charts without saving any picture."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist

TICKETS = "data/clean/tickets.csv"
FEATURES = "outputs/subscriber_features.csv"


# seaborn itself calls a matplotlib function that will be renamed; nothing in our code can change that.
@pytest.mark.filterwarnings("ignore:The set_bad function:PendingDeprecationWarning")
@pytest.mark.parametrize("chart, path", [(chart_city_bar, TICKETS), (chart_resolution_hist, TICKETS),
                                         (chart_corr_heatmap, FEATURES)])
def test_title_states_a_number(chart, path):
    fig = chart(pd.read_csv(path))
    assert any(ch.isdigit() for ch in fig.axes[0].get_title())
    plt.close(fig)


def test_city_bar_starts_at_zero_without_legend():
    fig = chart_city_bar(pd.read_csv(TICKETS))
    ax = fig.axes[0]
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    assert len(ax.patches) == 4
    plt.close(fig)


def test_histogram_has_more_than_five_bars():
    fig = chart_resolution_hist(pd.read_csv(TICKETS))
    assert len(fig.axes[0].patches) > 5
    plt.close(fig)
