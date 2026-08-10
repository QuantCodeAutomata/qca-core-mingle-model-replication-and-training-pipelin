import numpy as np
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from data.load_data import get_synthetic_panel, compute_log_returns


def test_shape():
    p = get_synthetic_panel(10, 100, 0)
    assert p.shape == (100, 10)


def test_positive():
    p = get_synthetic_panel(5, 50)
    assert np.all(p.values > 0)


def test_returns_shape():
    p = get_synthetic_panel(5, 100)
    r = compute_log_returns(p)
    assert r.shape == (99, 5)


def test_returns_finite():
    p = get_synthetic_panel(5, 100)
    r = compute_log_returns(p)
    assert np.all(np.isfinite(r.values))
