"""Fixed technical up2 candidate with explicit native support; no acquisition inference."""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np


@dataclass
class Window:
    samples: np.ndarray | None
    output_indices_100hz: np.ndarray
    native_left: np.ndarray
    native_right: np.ndarray
    storage_support: np.ndarray
    finite_support: np.ndarray
    acquisition_support: np.ndarray
    input_support_status: str


def output_index_for_exact_anchor(elapsed_seconds):
    """Reject a requested anchor off the actual native-t0 anchored 100 Hz grid."""
    index = Fraction(elapsed_seconds) * 100
    if index.denominator != 1 or index < 0:
        raise ValueError('Anchor must lie exactly on native-t0 anchored 100 Hz grid')
    return int(index)


def reference_coordinate_100hz(elapsed_seconds):
    """Preserve a fractional reference coordinate; this never rounds the pick."""
    return Fraction(elapsed_seconds) * 100


def fixed_taps():
    """firwin(41,.5,window=('kaiser',5)), then up2 amplitude scaling, float64."""
    # Explicit NumPy construction mirrors the single frozen windowed-sinc recipe.
    distance = np.arange(41, dtype=np.float64) - 20
    base = 0.5 * np.sinc(0.5 * distance) * np.kaiser(41, 5.0)
    base /= base.sum()
    return 2.0 * base


def native_50_to_100_window(x, *, first_output_index, taps, observed=None,
                            output_samples=3001):
    """Return y[m] = sum_n h[20+m-2*n] x[n] on t0 + m/100.

    Every original sample whose inserted-grid tap lies within [0,40] is
    required, even if a coefficient is numerically zero. Inserted upsample
    zeros are algebraic structure, not missing observations. No padding,
    gap interpolation, global filtering or reference-based crop is applied.
    """
    x = np.asarray(x)
    h = np.asarray(taps, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 3 or x.dtype.kind != 'f':
        raise ValueError('Expected three floating-point native components')
    if type(first_output_index) is not int or first_output_index < 0:
        raise ValueError('Output start must be a nonnegative integer')
    if type(output_samples) is not int or not 1 <= output_samples <= 3001:
        raise ValueError('Output size must be an integer in [1,3001]')
    if h.shape != (41,) or not np.isfinite(h).all() or not np.array_equal(h, h[::-1]):
        raise ValueError('Finite exactly symmetric 41-tap up2 filter required')
    if abs(float(h.sum()) - 2.0) > 2e-12:
        raise ValueError('Up2 FIR amplitude sum must equal two')
    # Identity pinning of the selected coefficients is a caller prerequisite.
    if observed is None:
        support = np.full(x.shape, -1, dtype=np.int8)
    else:
        support = np.asarray(observed)
        if support.shape != x.shape or support.dtype.kind not in 'biu':
            raise ValueError('Native provenance mask must match data and be integer')
        if not np.isin(support, [-1, 0, 1]).all():
            raise ValueError('Native provenance values must be -1,0,1')
    last = first_output_index + output_samples - 1
    if last + 20 > np.iinfo(np.int64).max:
        raise ValueError('Output FIR support index exceeds int64 range')
    indices = first_output_index + np.arange(output_samples, dtype=np.int64)
    # ceil((m-20)/2), floor((m+20)/2), without floating coordinates.
    left = (indices - 20 + 1) // 2
    right = (indices + 20) // 2
    storage = (left >= 0) & (right < x.shape[1])
    finite = np.zeros((3, output_samples), dtype=bool)
    acquisition = np.full((3, output_samples), -1, dtype=np.int8)
    acquisition[:, ~storage] = 0
    output = np.full((3, output_samples), np.nan, dtype=np.float64)
    for j in np.flatnonzero(storage):
        native_indices = np.arange(left[j], right[j] + 1, dtype=np.int64)
        tap_indices = 20 + indices[j] - 2 * native_indices
        values = x[:, left[j]:right[j] + 1]
        mask = support[:, left[j]:right[j] + 1]
        finite[:, j] = np.isfinite(values).all(axis=1)
        unavailable = (mask == 0).any(axis=1)
        known = (mask == 1).all(axis=1)
        acquisition[:, j] = np.where(unavailable, 0, np.where(known, 1, -1))
        if finite[:, j].all():
            with np.errstate(over='ignore', invalid='ignore'):
                output[:, j] = values.astype(np.float64, copy=False) @ h[tap_indices]
    if not storage.all():
        status = 'INSUFFICIENT_STORED_FILTER_SUPPORT'
    elif not finite.all():
        status = 'NONFINITE_FILTER_INPUT'
    elif not np.isfinite(output).all():
        status = 'NONFINITE_RESAMPLED_OUTPUT'
    elif (acquisition == 0).any():
        status = 'DECLARED_ACQUISITION_SUPPORT_UNAVAILABLE'
    elif (acquisition == -1).any():
        status = 'ACQUISITION_SUPPORT_UNKNOWN'
    else:
        status = 'SUPPORTED_UNDER_SUPPLIED_ACQUISITION_MASK'
    numerical = output if storage.all() and finite.all() and np.isfinite(output).all() else None
    return Window(numerical, indices, left, right, storage, finite, acquisition, status)
