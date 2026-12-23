"""Order tracking of the KAIST segments, only for the lower limits."""
import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline

MARGIN = 256                    # extra samples on each side for the interpolation
UPSAMPLING = 4
POINTS_PER_REVOLUTION = 2048
ALIGNMENT_ORDER = 29            # spectral line used to refine the speed record
ALIGNMENT_MIN_DB = 6.0          # minimum height of this line
ALIGNMENT_MAX_SHIFT = 0.015     # larger corrections are ignored
FINE_STEPS_PER_ORDER = 32


def _power_at_orders(y, first, step, count):
    # chirp z-transform at the orders first + k * step
    w = np.exp(-2j * np.pi * step / POINTS_PER_REVOLUTION)
    a = np.exp(2j * np.pi * first / POINTS_PER_REVOLUTION)
    x = signal.czt(y, m=count, w=w, a=a)
    return x.real ** 2 + x.imag ** 2


def _order_density(y, first, step, count):
    y = y - y.mean()
    window = signal.windows.hann(len(y), sym=False)
    return _power_at_orders(y * window, first, step, count) * (2.0 / (POINTS_PER_REVOLUTION * float((window ** 2).sum())))


def _line_position(orders, power):
    distance = np.abs(orders - ALIGNMENT_ORDER)
    near = np.where(distance <= 0.45)[0]
    j = near[int(np.argmax(power[near]))]
    shift = 0.0
    if 0 < j < len(power) - 1 and power[j - 1] > 0 and power[j + 1] > 0 and power[j] > 0:
        # parabola through the peak and its two neighbors
        y0, y1, y2 = np.log10(power[j - 1]), np.log10(power[j]), np.log10(power[j + 1])
        curvature = y0 - 2 * y1 + y2
        shift = float(np.clip(0.5 * (y0 - y2) / curvature, -1, 1)) if curvature != 0 else 0.0
    surroundings = float(np.median(power[(distance >= 0.25) & (distance <= 0.45)]))
    height = 10 * np.log10(power[j] / surroundings) if surroundings > 0 and power[j] > 0 else np.nan
    return float(orders[j] + shift / FINE_STEPS_PER_ORDER), float(height)


def order_spectra(x, t, rotation_hz, fs, length, center_hz, spacing_hz, count, output_channels):
    """Order spectra of one segment as PSDs on the frequency axis at the center speed."""
    # shaft angle in revolutions; x and t include MARGIN samples on each side
    theta = np.concatenate([[0.0], np.cumsum(0.5 * (rotation_hz[1:] + rotation_hz[:-1])) / fs])
    t_up = t[0] + np.arange(len(t) * UPSAMPLING) / (fs * UPSAMPLING)
    splines = [CubicSpline(t_up, signal.resample_poly(x[:, c], UPSAMPLING, 1)) for c in range(x.shape[1])]

    def resample(scale):
        angle = theta * scale
        start, stop = angle[MARGIN], angle[MARGIN + length - 1]
        n_points = int(np.floor((stop - start) * POINTS_PER_REVOLUTION))
        times = np.interp(start + np.arange(n_points) / POINTS_PER_REVOLUTION, angle, t)
        return [spline(times) for spline in splines]

    # correct the speed with the 29th order and resample again
    y = resample(1.0)
    n_fine = int(round(9.0 * FINE_STEPS_PER_ORDER)) + 1
    fine = 24.5 + np.arange(n_fine) / FINE_STEPS_PER_ORDER
    total = np.zeros(n_fine)
    for channel in y:
        power = _order_density(channel, 24.5, 1.0 / FINE_STEPS_PER_ORDER, n_fine)
        reference = np.median(power[(fine >= 25) & (fine <= 33)])
        if reference > 0:
            total += power / reference
    position, height = _line_position(fine, total)
    scale = position / ALIGNMENT_ORDER
    if np.isfinite(height) and height >= ALIGNMENT_MIN_DB and abs(scale - 1.0) <= ALIGNMENT_MAX_SHIFT:
        y = resample(scale)

    out = []
    for c in output_channels:
        density = _order_density(y[c], 0.0, spacing_hz / center_hz, count)
        density[0] *= 0.5  # 0 Hz is not doubled in a one-sided PSD
        out.append(density / center_hz)
    return np.stack(out)
