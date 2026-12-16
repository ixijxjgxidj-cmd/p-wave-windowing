"""Pure numerical operators. Mathematical support never certifies acquisition/UTC."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import numpy as np
from scipy.signal import firwin

RATES = (40, 50, 100, 125, 200, 500)
FROZEN50_ARRAY_SHA = 'd5b833fe193b02118f064e8c1fd642b3e382b58fec29546d70238c4a07d93660'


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


def exact_output_index(elapsed_seconds):
    """Index on actual native-t0 + m/100; no rounding a requested anchor."""
    value = Fraction(elapsed_seconds) * 100
    if value.denominator != 1 or value < 0:
        raise ValueError('Anchor must be exactly on the nonnegative native-t0 100 Hz grid')
    return int(value)


def ratio(native_rate):
    if type(native_rate) is not int or native_rate not in RATES:
        raise ValueError('Only the six fixed integer native rates are qualified')
    value = Fraction(100, native_rate)
    return value.numerator, value.denominator


def frozen50_taps(recipe_path):
    value = json.loads(open(recipe_path, encoding='utf8').read())
    h = np.asarray(value['fir']['coefficients'], dtype='<f8')
    if h.shape != (41,) or hashlib.sha256(h.tobytes()).hexdigest() != FROZEN50_ARRAY_SHA:
        raise ValueError('The frozen original 50 Hz coefficient bytes are required')
    return h


def fixed_taps(native_rate, taps50):
    up, down = ratio(native_rate)
    if native_rate == 100:
        return np.array([1.0], dtype=np.float64)
    if native_rate == 50:
        h = np.asarray(taps50, dtype='<f8')
        if h.shape != (41,) or hashlib.sha256(h.tobytes()).hexdigest() != FROZEN50_ARRAY_SHA:
            raise ValueError('50 Hz cannot regenerate or substitute the frozen taps')
        return h.copy()
    extent = max(up, down)
    return up * firwin(20 * extent + 1, 1.0 / extent, window=('kaiser', 5.0))


def resample_native_window(x, *, native_rate, first_output_index, taps50,
                           observed=None, output_samples=3001, old50_adapter=None):
    """Resample native component order in FP64 with complete inclusive FIR support.

    x starts at actual native-t0. No inferred halo, padding or sample interpolation.
    Even a numerically zero FIR tap requires its native observation to be stored.
    The optional old50_adapter is an identity-pinned original callable; using it
    makes the entire 50 Hz numerical/mask algorithm exactly the frozen pathway.
    """
    up, down = ratio(native_rate)
    if type(first_output_index) is not int or first_output_index < 0:
        raise ValueError('first_output_index must be a nonnegative Python integer')
    if type(output_samples) is not int or not 1 <= output_samples <= 3001:
        raise ValueError('output_samples must be an integer in [1,3001]')
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] != 3 or x.dtype.kind not in 'fiu':
        raise ValueError('Three real native components required')
    values64 = x.astype(np.float64, copy=False)
    h = fixed_taps(native_rate, taps50)
    if native_rate == 50:
        if old50_adapter is None:
            raise ValueError('50 Hz must reuse the identity-pinned original adapter')
        return old50_adapter(values64, first_output_index=first_output_index,
                             taps=h, observed=observed, output_samples=output_samples)
    if observed is None:
        support = np.full(x.shape, -1, dtype=np.int8)
    else:
        support = np.asarray(observed)
        if (support.shape != x.shape or support.dtype.kind not in 'biu'
                or not np.isin(support, [-1, 0, 1]).all()):
            raise ValueError('Acquisition mask must match and contain only -1,0,1')
    half = (len(h) - 1) // 2
    last = first_output_index + output_samples - 1
    if last * down + half + up - 1 > np.iinfo(np.int64).max:
        raise ValueError('Inclusive FIR support coordinates exceed int64')
    indices = first_output_index + np.arange(output_samples, dtype=np.int64)
    left = (indices * down - half + up - 1) // up
    right = (indices * down + half) // up
    storage = (left >= 0) & (right < x.shape[1])
    finite = np.zeros((3, output_samples), dtype=bool)
    acquisition = np.full((3, output_samples), -1, dtype=np.int8)
    acquisition[:, ~storage] = 0
    output = np.full((3, output_samples), np.nan, dtype=np.float64)
    for j in np.flatnonzero(storage):
        native_indices = np.arange(left[j], right[j] + 1, dtype=np.int64)
        tap_indices = half + indices[j] * down - native_indices * up
        segment = values64[:, left[j]:right[j] + 1]
        mask = support[:, left[j]:right[j] + 1]
        finite[:, j] = np.isfinite(segment).all(axis=1)
        acquisition[:, j] = np.where((mask == 0).any(axis=1), 0,
                                     np.where((mask == 1).all(axis=1), 1, -1))
        if finite[:, j].all():
            with np.errstate(over='ignore', invalid='ignore'):
                output[:, j] = segment[:, 0] if native_rate == 100 else segment @ h[tap_indices]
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


def source_axis_matrix(azimuths, dips):
    """Rows are native positive axes, columns [Z-up,N,E]. Exact cardinals snap by definition."""
    if len(azimuths) != 3 or len(dips) != 3:
        raise ValueError('Exactly three declared source axes required')
    rows = []
    for az, dip in zip(azimuths, dips):
        az, dip = float(az), float(dip)
        if not np.isfinite([az, dip]).all() or not -90 <= dip <= 90:
            raise ValueError('Finite azimuth and dip in [-90,90] required')
        az %= 360
        if dip in (-90.0, 90.0):
            rows.append([1.0 if dip == -90 else -1.0, 0.0, 0.0])
        elif dip == 0.0 and az in (0.0, 90.0, 180.0, 270.0):
            rows.append({0.0: [0., 1., 0.], 90.0: [0., 0., 1.],
                         180.0: [0., -1., 0.], 270.0: [0., 0., -1.]}[az])
        else:
            ar, dr = np.deg2rad([az, dip])
            rows.append([-np.sin(dr), np.cos(dr) * np.cos(ar), np.cos(dr) * np.sin(ar)])
    return np.asarray(rows, dtype=np.float64)


def signed_cardinal_map(matrix):
    a = np.asarray(matrix, dtype=np.float64)
    if a.shape != (3, 3) or not np.isin(a, [-1., 0., 1.]).all():
        return None
    active = a != 0
    if not (active.sum(axis=0) == 1).all() or not (active.sum(axis=1) == 1).all():
        return None
    return [(int(np.flatnonzero(active[:, j])[0]),
             float(a[np.flatnonzero(active[:, j])[0], j])) for j in range(3)]


def native_components_to_zne(x, *, azimuths, dips, response_structure_sha256,
                             component_rates, input_units, output_units):
    """No gain correction or response removal. Mixing oblique counts requires identical responses."""
    values = np.asarray(x).astype(np.float64, copy=False)
    if values.ndim != 2 or values.shape[0] != 3 or not np.isfinite(values).all():
        raise ValueError('Finite three-component numerical input required')
    a = source_axis_matrix(azimuths, dips)
    mapping = signed_cardinal_map(a)
    if mapping is not None:
        return np.stack([values[row] * sign for row, sign in mapping]), {
            'mode': 'EXACT_SIGNED_CARDINAL_PERMUTATION', 'matrix': a.tolist(),
            'response_mixing': False}
    digests = response_structure_sha256
    if (len(digests) != 3 or not all(isinstance(s, str) and len(s) == 64
                                   and all(c in '0123456789abcdef' for c in s) for s in digests)
            or len(set(digests)) != 1):
        raise ValueError('Oblique mixing requires identical full Response structure SHA-256')
    for label, declarations in [('rate', component_rates), ('input unit', input_units),
                                 ('output unit', output_units)]:
        if len(declarations) != 3 or len(set(declarations)) != 1 or declarations[0] is None:
            raise ValueError('Oblique mixing requires identical declared ' + label)
    if (not isinstance(component_rates[0], (int, float)) or not np.isfinite(component_rates[0])
            or component_rates[0] <= 0 or not all(isinstance(u, str) and u.strip()
              for u in (*input_units, *output_units))):
        raise ValueError('Oblique mixing needs finite positive rate and nonempty units')
    determinant, condition = float(np.linalg.det(a)), float(np.linalg.cond(a))
    if not condition < 10.0 or not abs(determinant) > 0.1:
        raise ValueError('Oblique source axes fail fixed cond<10 and abs(det)>.1 gates')
    return np.linalg.solve(a, values), {'mode': 'OBLIQUE_SOLVE_IDENTICAL_RESPONSE_ONLY',
        'matrix': a.tolist(), 'condition': condition, 'determinant': determinant,
        'response_structure_sha256': digests[0], 'response_mixing': True}


def resample_then_zne_fp32(x, *, native_rate, first_output_index, taps50, orientation,
                          observed=None, output_samples=3001, old50_adapter=None):
    """Original-component FIR -> FP64 orientation -> one FP32 cast, conditional on support."""
    window = resample_native_window(x, native_rate=native_rate,
        first_output_index=first_output_index, taps50=taps50, observed=observed,
        output_samples=output_samples, old50_adapter=old50_adapter)
    if window.samples is None:
        return None, window, None
    if list(orientation['component_rates']) != [native_rate] * 3:
        raise ValueError('All original components must share the actual native rate')
    output64, details = native_components_to_zne(window.samples, **orientation)
    with np.errstate(over='ignore'):
        output32 = output64.astype(np.float32)
    if not np.isfinite(output32).all():
        raise ValueError('FP32 cast overflow; no qualified finite model input')
    return output32, window, details
