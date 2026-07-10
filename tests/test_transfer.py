from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve

from museamr.metrics import roc_upper_left_threshold


def test_threshold_is_roc_point_closest_to_upper_left():
    labels = np.asarray([0, 0, 0, 1, 1, 1])
    probabilities = np.asarray([0.05, 0.25, 0.70, 0.40, 0.65, 0.90])
    fpr, tpr, thresholds = roc_curve(labels, probabilities)
    finite = np.isfinite(thresholds)
    expected = thresholds[finite][np.argmin(np.square(fpr[finite]) + np.square(1.0 - tpr[finite]))]

    assert roc_upper_left_threshold(labels, probabilities) == expected
