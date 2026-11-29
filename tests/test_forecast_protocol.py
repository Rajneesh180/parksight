import numpy as np
import pandas as pd
import pytest

from parksight.forecast.graph import daily_tensor, knn_edges, select_cells
from parksight.forecast.windows import purged_split, window_starts


def test_target_dates_do_not_overlap():
    horizon = 7
    train, val, test = purged_split(window_starts(150, 21, horizon), horizon)
    assert max(train) + horizon <= min(val)
    assert max(val) + horizon <= min(test)
    assert train and val and test
    target_dates = lambda starts: {d for s in starts for d in range(s, s + horizon)}
    assert not target_dates(train) & target_dates(val)
    assert not target_dates(val) & target_dates(test)


def test_short_series_is_rejected():
    with pytest.raises(ValueError):
        purged_split(window_starts(30, 21, 7), 7)


def test_calendar_preserves_missing_days_and_unselected_observations():
    frame = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-03", "2024-01-04"],
        "cell": ["12.9,77.6", "12.9,77.6", "13.0,77.7"],
        "severity": [.5, 1., 1.],
    })
    cells = select_cells(frame[frame.date <= "2024-01-03"], 1)
    counts, severity, dates, coords = daily_tensor(frame, cells)
    assert dates == ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    np.testing.assert_array_equal(counts[:, 0], [1., 0., 1., 0.])
    np.testing.assert_array_equal(severity[:, 0], [.5, 0., 1., 0.])
    assert coords.shape == (1, 2)


def test_small_graph():
    edges, weights = knn_edges(np.array([[0., 0.]]))
    assert edges.shape == (2, 0)
    assert weights.size == 0
    edges, weights = knn_edges(np.array([[0., 0.], [1., 1.]]))
    assert edges.shape[0] == 2
    assert np.all(np.isfinite(weights))
    assert set(edges.ravel()) == {0, 1}
