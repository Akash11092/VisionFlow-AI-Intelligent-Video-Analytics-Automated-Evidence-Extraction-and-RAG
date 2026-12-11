import pytest
from backend import anomaly

def test_flags_outlier_and_needs_data():
    rows = [{"duration": 5 + i % 3 * .1, "mean_motion": .05, "speed": .1, "object_count": 1, "id": i} for i in range(30)]
    rows.append({"duration": 60, "mean_motion": .5, "speed": 2, "object_count": 9, "id": 99})
    assert 99 in [r["id"] for r in anomaly.flag(rows)]
    with pytest.raises(ValueError):
        anomaly.flag(rows[:5])
