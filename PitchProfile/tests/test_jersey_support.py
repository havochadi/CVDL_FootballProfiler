
import numpy as np
from football_profiler import jersey


def test_single_reading_current_behaviour():
    scores = np.array([0.92])
    text = np.array(["7"])
    conf = np.array([0.99])

    result = jersey.aggregate(scores, text, conf)

    assert result["number"] == 7
    assert result["confidence"] == 1.0
    assert result["legible_crops"] == 1


def test_multiple_readings():
    scores = np.array([0.92, 0.72, 0.65])
    text = np.array(["7", "9", "9"])
    conf = np.array([0.99, 0.90, 0.90])

    result = jersey.aggregate(scores, text, conf)

    assert result["number"] == 9
    assert result["legible_crops"] == 3



def test_minimum_support_rejects_single_reading():
    scores = np.array([0.92])
    text = np.array(["7"])
    conf = np.array([0.99])

    result = jersey.aggregate(scores, text, conf, min_support=2)

    assert result["number"] is None
    assert result["legible_crops"] == 1


def test_minimum_support_accepts_agreeing_readings():
    scores = np.array([0.92, 0.72, 0.65])
    text = np.array(["7", "9", "9"])
    conf = np.array([0.99, 0.90, 0.90])

    result = jersey.aggregate(scores, text, conf, min_support=2)

    assert result["number"] == 9
    assert result["legible_crops"] == 3



def test_read_groups_minimum_support(monkeypatch):
    # Simulate model predictions without loading model weights
    monkeypatch.setattr(
        jersey, "models", lambda: (None, None, None)
    )
    monkeypatch.setattr(
        jersey, "_legibility",
        lambda crops, model, device:
            np.array([0.92, 0.92, 0.72, 0.65])
    )
    monkeypatch.setattr(
        jersey, "_read",
        lambda crops, model, device:
            (["7", "7", "9", "9"], [0.99, 0.99, 0.90, 0.90])
    )

    groups = {
        "player1": [object()],
        "player2": [object(), object(), object()]
    }

    # Original behaviour
    original = jersey.read_groups(groups)
    assert original["player1"]["number"] == 7
    assert original["player2"]["number"] == 9

    # Proposed safeguard
    guarded = jersey.read_groups(groups, min_support=2)
    assert guarded["player1"]["number"] is None
    assert guarded["player2"]["number"] == 9
