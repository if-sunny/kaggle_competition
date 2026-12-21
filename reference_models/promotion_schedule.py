"""识别全链异常和单店促销空白，提供同星期排期估计。"""

from dataclasses import replace

import numpy as np

def unusual_schedule(counts, day):
    if day < 56:
        return False
    reference = counts[day-7*np.arange(1, 9)]
    typical_size = np.median(reference.sum(axis=(1, 2)))
    typical_spread = np.median(np.log1p(reference).std(axis=1).mean(axis=1))
    observed = counts[day]
    return bool(typical_size > 0 and observed.sum() > 1.45 * typical_size and
                np.log1p(observed).std(axis=0).mean() < .65 * typical_spread)

def weekday_schedule(counts, day, end):
    indices = [day + offset for offset in (-14, -7, 7, 14) if 0 <= day + offset < end]
    return np.median(counts[indices], axis=0)

def checked_panel(panel, cutoff):
    horizon = panel.horizon
    counts = panel.promos[:cutoff+horizon].reshape(-1, len(panel.stores), len(panel.families))
    flagged = [d for d in range(cutoff, len(counts)) if unusual_schedule(counts, d)]
    if not flagged:
        return panel, []
    adjusted = panel.promos.copy()
    for d in flagged:
        adjusted[d] = weekday_schedule(counts, d, len(counts)).ravel()
    return replace(panel, promos=adjusted), [str(panel.dates[d]) for d in flagged]