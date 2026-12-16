"""Evaluation window placement and P-wave picking."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (20261106, 20261107, 20261108)
REGIONS = {'CEED': 'California', 'PNSN': 'Pacific Northwest', 'BR': 'BR'}
BINS = ('[0.07,3)', '[3,4)', '[4,8)', '[8,12)', '[12,27)', '[27,29.93]')


def require(condition, message):
    if not condition:
        raise ValueError(message)
