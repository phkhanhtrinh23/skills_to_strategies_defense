import numpy as np

from sps.metrics import threshold_at_fpr


def test_strict_threshold_respects_cap_with_tied_clean_scores():
    scores = np.asarray([0.0] * 90 + [0.5] * 10)
    threshold = threshold_at_fpr(scores, 0.05)
    predictions = scores > threshold
    assert predictions.mean() <= 0.05
