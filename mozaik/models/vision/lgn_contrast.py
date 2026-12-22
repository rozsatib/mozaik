"""Population contrast tuning for deterministic and spiking LGN readouts.

Configuration
-------------
The scientific-full and temporal-spread production presets use the 50 ms
Version A spiking pathway. Set ``population_contrast='B'`` for the
sensitivity population, or ``None`` for the signed-saturation pathway.
When ``temporal_compensation`` is ``None``, the component loads the filter
bundled with the selected lookup. A supplied filter must match the one used
in the current sweep. The component checks the sampled RF configuration,
AdExp cell and Kara-noise operating point against the calibration.

For deterministic rates use ``lgn.create_contrast_rate_model(version='A',
contrast_tau_ms=50)``. Version B is the sensitivity population. The original
rate configuration defaults to 25 ms. Presentations and blanks must span
whole visual frames. A 140 ms blank spans 40 frames at 3.5 ms.

The production calibration uses the Lo-adaptation native
``aeif_cond_exp_sc_nc`` cell, a 0.1 ms integration step, Cai RFs sampled at
3.5 ms, and a 45 cd/m² photopic background. The packaged
``data/lgn_x_contrast_current_calibration.json`` contains the lookup knots,
compensator coefficients and operating-point provenance. Its 5.301339 Hz
inverse passed the independent reference tests. At 2 Hz the high-drive ON
F1 error reaches 15.4%. See ``doc/lgn_model_setup.md`` for the production
measurements and the accepted limitation.

From local contrast to current
------------------------------
Each cell draws its contrast exponent n and half-saturation contrast c50
jointly from the bundled population table. The 50 ms configuration multiplies
c50 by 0.88951367 in A and 1.33956222 in B. In the canonical self-g calibration,
the 4 Hz attenuation is measured from the sampled contrast RFs of the
scientific-full population. The resulting preferred-grating modulation R_opt
is an independent lognormal draw with log-space mean and standard deviation
of (3.849192, 0.376733) in A and (3.838900, 0.383907) in B. The archived
current lookup retains its original 50 ms amplitude calibration.

On each frame the stimulus contrast is computed relative to the visual-field
mean. Twice the local contrast mean square, averaged in a Gaussian window
with the cell's centre width, is smoothed with a 50 ms exponential. The
square root of the smoothed energy, floored at 0.02, gives the local contrast
c. The target output F1 in spikes/s is R_opt * c**n / (c**n + c50**n).

For a target F1 of F, the polarity-specific lookup J(F) gives the measured
pre-compensation current amplitude. The contrast RF impulse response for
each frame is multiplied by J(F) / (c * L1), where L1 is the linear contrast
RF amplitude per unit contrast at that cell's preferred full-field grating.
The division by c accounts for the carrier's existing contrast dependence.
Scaling each impulse before accumulation preserves that frame's gain for the
lifetime of its RF contribution. A separate nonlinear gain acts on the
patch-mean luminance response. The contrast and luminance currents are
summed and passed through the unit-DC compensator once before injection.
Contrast energy, RF tails and compensation history carry through blanks and
presentations. The first current in each segment is scheduled on the next
simulator tick, the earliest NEST permits. A simulator reset restores the
blank state.

Historical calibration protocol and results
-------------------------------------------
The sections below describe the earlier calibration, archived in
``data/lgn_x_contrast_current_calibration_historical.json``.

Fitting the temporal compensator
--------------------------------
The compensator corrects the frequency-dependent gain and phase of the
noisy AdExp cell near the photopic operating point. For each polarity, eight
independent 0.1 nA RMS Gaussian probes were added to the blank current. Each
had flat spectral amplitude through 100 Hz, a cosine taper to zero at 125 Hz
and 200 s of measurement following a 1 s blank. Each probe drove 50 cells
with independent internal noise. Their mean spike counts were converted to
rates in 3.5 ms bins. The transfer H(f) was the sum of the probe-to-rate
cross-spectra divided by the sum of the probe power spectra, using 1,024-sample
Hann windows with 50% overlap. Separate ±0.1 nA DC steps with 400 trials per
step gave slopes of 54.55 spikes/s/nA ON and 38.30 OFF. Dividing by these
slopes gave the normalized H_N(f), with H_N(0) = 1.

The inverse target in the reliable band was conj(H_N) / (abs(H_N)**2 + 0.01).
Starting at 1 Hz, the band ended at the last frequency before three consecutive
bins failed the coherence threshold of 0.5 or the relative jackknife standard
error threshold of 10%. The target tapered to unity over 10 Hz beyond that
edge and was set to unity at DC. Weighted complex least squares gave one
causal FIR per polarity, with 428 coefficients at 3.5 ms spacing starting
at zero lag and summing to one. The weights used maximum normalized RF power
over 25 temporal-scale quantiles plus a floor of 0.01, with a factor of 0.1
outside the band and its taper. Ridge regularization used 10**-8 times the
mean diagonal of the normal matrix.

The reliable band extended to 30.41 Hz ON and 19.81 Hz OFF. The median absolute
complex residual abs(H_N(f) * C(f) - 1) in-band was 0.077 ON and 0.081 OFF,
where C(f) is the compensator response. At 5.3013 Hz the compensated gain and
phase were 0.953 and −1.47° ON, and 0.936 and −3.18° OFF.

Fitting the current lookup
--------------------------
The population curves specify output F1. The input current needed to produce
it depends on AdExp, adaptation and noise. The sweep measured that conversion
and tested whether one lookup per polarity could be used across frequencies
with the same compensator.

1. Hold the RF-derived baseline at 0.177834 nA ON and −0.120053 nA OFF. Keep
   the intrinsic parameters and Gaussian current noise fixed. Blank rates
   were 17.13 ± 0.07 spikes/s ON and 8.22 ± 0.07 OFF (mean ± SEM).
2. Pass sinusoidal current through the compensator. Sweep input amplitudes
   of 0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 1.3, 1.6, 2, 2.5, 3.2 and
   4 nA at 2, 3.5, 5.3013, 7.5 and 10 Hz. Each condition used 96 independent
   trials, a 2.002 s blank, 2.002 s of settling and about 12 s of measurement
   over whole cycles. Per trial, sum exp(-2*pi*j*f*t) over spike times t
   relative to the measurement start and multiply by 2/T. Times and the
   measurement duration T are in seconds. The magnitude and argument of the
   mean complex coefficient across trials give F1 and phase.
3. Use bin 19 of the 1,024-sample compensation grid at 3.5 ms as the reference
   (5.301339 Hz), the closest bin to the undilated RF's 5.40 Hz preference.
   An independent reference sweep repeated 4 nA and added 5, 6.5, 8, 10 and
   12 nA. The 4 nA estimates agreed within 0.04 spikes/s ON and 0.02 OFF. The
   lookup uses the original 4 nA measurement.
4. Anchor the zero-current modulation at zero and invert the measured
   increasing branch by linear interpolation with F1 as the independent
   variable. At 35 spikes/s F1, the currents are 0.765 nA ON and 0.991 nA OFF.
   At 12 nA the lookup reaches 176.91 spikes/s ON and 178.38 OFF. Requests
   above the measured domain raise an error.

Frequency-sweep error
---------------------
The amplitude columns give the maximum absolute relative F1 error when the
reference lookup is applied at each frequency to target amplitudes of 10, 20,
35, 50, 70, 90 and 105 spikes/s. The phase columns compare the phase at the
same output F1 across frequencies, using the inverse measured at each
frequency. This removes phase changes due solely to a different F1 amplitude.

=========== =========== =========== ============ ============
Frequency   ON F1 error OFF F1 err. ON phase     OFF phase
=========== =========== =========== ============ ============
2.0 Hz      8.89%       3.32%       5.54°        4.46°
3.5 Hz      2.96%       3.25%       5.26°        3.26°
5.3013 Hz   0%          0%          0°           0°
7.5 Hz      1.39%       2.14%       3.27°        3.17°
10.0 Hz     2.31%       7.62%       4.67°        3.98°
=========== =========== =========== ============ ============

The reference row is zero by construction. The extended sweep adds lookup
knots up to 12 nA at the reference frequency. The cross-frequency errors were
measured only through 105 spikes/s target F1.

End-to-end check at 50 ms
-------------------------
Six ON and six OFF Version A cells were tested with 64 independent spike
trials per condition. Gratings were tested at 10%, 40% and 100% contrast at
5.3013 Hz, and at 40% contrast at 3.5 and 7.5 Hz. All 57 of the 60
cell-condition pairs with deterministic F1 of at least 5 spikes/s were
within 10% of the rate prediction. The median and maximum absolute F1 errors
were 1.22% and 7.76%. The median and maximum absolute phase errors were 1.00°
and 9.29°.

Eight cells were tested with the Cai bar sequence at a 14 ms onset period.
Median centre peak timing agreed between rates and spikes with 14 ms bars at
50% and 100% and with 3.5 ms bars at 100%. For 14 ms bars at 100%, the median
spike centre amplitude was 0.88 times the rate prediction and the median
centre-normalized surround projection was 1.04 times the rate prediction.
With 3.5 ms bars at 100%, the two steep cells had rate-model surround-band
trough magnitudes of 0.028 and 0.033 spikes/s and spike-derived magnitudes of
0.86 and 0.74 spikes/s, respectively. The short-flash surround showed weaker
agreement than grating F1 or bar centre timing in this panel.
"""

from dataclasses import dataclass
from importlib.resources import files
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

_POPULATION = {"A": (0.886, 3.940, 0.341), "B": (1.345, 3.929, 0.349)}
_POPULATION_50_MS = {
    "A": (0.8895136689859311, 3.8491919237533088, 0.37673265752730495),
    "B": (1.339562216852332, 3.8389000472132935, 0.3839065222331176),
}
_HISTORICAL_POPULATION_50_MS = {
    "A": (0.8895136689859311, 3.940, 0.341),
    "B": (1.339562216852332, 3.929, 0.349),
}
CALIBRATED_TAU_MS = 50.0
_SPONTANEOUS_RATE = {"X_ON": 17.0, "X_OFF": 8.0}
_CONTRAST_FLOOR = 0.02
_CONTRAST_GRID = np.geomspace(_CONTRAST_FLOOR, 4.0, 512)
_CONTRAST_TAU_MS = 25.0

# Parameterize the inverse by r0/F1 on [0, 1]. Its multiplier A/F1 goes
# from 2 at infinite drive to 1 where rectification first takes effect.
_BASELINE_OVER_DRIVE = np.linspace(0.0, 1.0, 4097)
_RECTIFIED_FRACTION = (
    0.5
    + (
        np.arcsin(_BASELINE_OVER_DRIVE)
        + _BASELINE_OVER_DRIVE * np.sqrt(1.0 - _BASELINE_OVER_DRIVE**2)
    )
    / np.pi
)
_BASELINE_OVER_F1 = _BASELINE_OVER_DRIVE / _RECTIFIED_FRACTION
_DRIVE_OVER_F1 = 1.0 / _RECTIFIED_FRACTION


@dataclass(frozen=True)
class ContrastTuning:
    """Assigned curve and linear normalization of a single receptive field."""

    source_index: int
    n: float
    c50: float
    r_opt: float
    preferred_sf_cpd: float
    preferred_tf_hz: float
    linear_f1: float
    spontaneous_rate: float


@dataclass(frozen=True)
class ContrastRateResponse:
    """Segment-relative times and rates by polarity, in local cell order."""

    times_ms: np.ndarray
    rates_spikes_per_s: dict[str, np.ndarray]


def _preferred_grating(operator, frame_ms):
    """Find the peak of the sampled contrast RF for gratings varying along x."""
    rf = operator.receptive_field
    spatial, temporal = operator.contrast_x_factors()
    rf_seconds = rf.temporal_resolution / 1000.0
    frame_seconds = frame_ms / 1000.0
    sf_limit = 0.5 / rf.spatial_resolution
    tf_limit = 0.5 / frame_seconds

    def transfer(sf, tf):
        x_phase = np.exp(2j * np.pi * np.outer(sf, rf.x_coordinates))
        t_phase = np.exp(-2j * np.pi * np.outer(tf, rf.time_points / 1000.0))
        # A visual frame is held across all RF samples it covers.
        hold = np.sinc(tf * frame_seconds) / np.sinc(tf * rf_seconds)
        return np.abs((x_phase @ spatial) @ (t_phase @ temporal).T) * hold

    sf_grid = np.geomspace(0.1 / (rf.spatial_resolution * rf.shape[1]), sf_limit, 48)
    tf_grid = np.r_[0.0, np.geomspace(tf_limit * 1e-4, tf_limit, 63)]
    response = transfer(sf_grid, tf_grid)
    i, j = np.unravel_index(response.argmax(), response.shape)
    peak = response[i, j]
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError("The sampled contrast receptive field has no grating response")

    # Normalize the objective so termination tolerances work across RF scales.
    result = minimize(
        lambda f: -transfer(f[0], f[1])[0, 0] / peak,
        (sf_grid[i], tf_grid[j]),
        method="Nelder-Mead",
        bounds=((0.0, sf_limit), (0.0, tf_limit)),
        options={"xatol": 1e-6},
    )
    if not result.success:
        raise ValueError("Could not locate the sampled contrast RF's grating peak")
    sf, tf = result.x
    return float(sf), float(tf), float(-result.fun * peak)


def _target_f1(tuning, contrast):
    return tuning.r_opt * expit(tuning.n * (np.log(contrast) - np.log(tuning.c50)))


def _gain(tuning, contrast):
    """Convert the target output F1 to drive per unit contrast."""
    target = _target_f1(tuning, contrast)
    baseline = tuning.spontaneous_rate
    multiplier = np.interp(
        baseline / np.maximum(target, baseline),
        _BASELINE_OVER_F1,
        _DRIVE_OVER_F1,
    )
    return target * multiplier / contrast


def _spatial_weights(rf):
    sigma = rf.func_params.sigma_c
    x = np.exp(-0.5 * (rf.x_coordinates / sigma) ** 2)
    y = np.exp(-0.5 * (rf.y_coordinates / sigma) ** 2)
    return x / x.sum(), y / y.sum()


def _contrast_energy(normalized, weights_x, weights_y):
    return 2.0 * (weights_y @ (normalized**2 @ weights_x))


def _population_tunings(lgn, version, frame_ms, tau_ms):
    if version not in _POPULATION:
        raise ValueError("LGN contrast population version must be A or B")
    population = _POPULATION_50_MS if tau_ms == CALIBRATED_TAU_MS else _POPULATION
    native_cell = lgn.parameters.get("cell")
    if tau_ms == CALIBRATED_TAU_MS and native_cell is not None:
        _, historical = _select_current_calibration(
            native_cell.model, native_cell.params.as_dict()
        )
        if historical:
            population = _HISTORICAL_POPULATION_50_MS
    k, mu, sigma = population[version]
    resource = files(__package__).joinpath("data/lgn_x_contrast_population_weights.csv")
    with resource.open() as stream:
        table = np.genfromtxt(stream, delimiter=",", names=True)
    n, c50 = table["n"], k * table["duong_c50"]
    weights = table[f"{version}_weight"]
    probabilities = weights / weights.sum()
    seed = int(lgn.model.parameters.pynn_seed)
    tunings = {}
    for polarity_index, (polarity, baseline) in enumerate(_SPONTANEOUS_RATE.items()):
        source_indices = lgn.population_plan[polarity]["source_indices"][
            lgn.sheets[polarity].pop._mask_local
        ]
        group = []
        for cell, index in zip(lgn.input_cells[polarity], source_indices, strict=True):
            index = int(index)
            rng = np.random.default_rng([seed, 0x4C474E43, polarity_index, index])
            row = rng.choice(len(n), p=probabilities)
            r_opt = float(rng.lognormal(mu, sigma))
            sf, tf, f1 = _preferred_grating(cell.kernel_response_operator, frame_ms)
            group.append(
                ContrastTuning(
                    index, float(n[row]), float(c50[row]), r_opt, sf, tf, f1, baseline
                )
            )
        tunings[polarity] = tuple(group)
    return tunings


def load_current_calibration(cell_model=None, cell_params=None):
    """Read the production lookup, using the archived lookup for its native cell."""
    return _select_current_calibration(cell_model, cell_params)[0]


def _select_current_calibration(cell_model, cell_params):
    data = files(__package__).joinpath("data")
    calibration = json.loads(
        data.joinpath("lgn_x_contrast_current_calibration.json").read_text(
            encoding="utf8"
        )
    )
    active = calibration["temporal_compensation"]["provenance"]
    if cell_params is None or (
        cell_model == active["cell_model"] and cell_params == active["cell_params"]
    ):
        return calibration, False
    historical = json.loads(
        data.joinpath("lgn_x_contrast_current_calibration_historical.json").read_text(
            encoding="utf8"
        )
    )
    recorded = historical["temporal_compensation"]["provenance"]
    if cell_model == recorded["cell_model"] and cell_params == recorded["cell_params"]:
        return historical, True
    return calibration, False


class PopulationContrastCurrentGain:
    """Scale each RF impulse using the calibrated, signed-current contrast path."""

    def __init__(self, rf, tuning, lookup, frame_ms, linear_scaler):
        self.tuning = tuning
        self.weights_x, self.weights_y = _spatial_weights(rf)
        self.energy_update = -np.expm1(-frame_ms / CALIBRATED_TAU_MS)
        self.f1 = np.asarray(lookup["target_f1_hz"])
        self.current = np.asarray(lookup["current_amplitude_nA"])
        # The existing current injector scales both pathways after compensation.
        self.normalization = tuning.linear_f1 * linear_scaler
        self.reset()

    def reset(self):
        self.mean_square = 0.0

    def advance_blank(self, duration_ms):
        self.mean_square *= np.exp(-duration_ms / CALIBRATED_TAU_MS)

    def scale_impulse(self, impulse, patch, frame_mean):
        if frame_mean <= 0.0:
            self.mean_square *= 1.0 - self.energy_update
            return np.zeros_like(impulse)
        normalized = (patch - frame_mean) / frame_mean
        energy = _contrast_energy(normalized, self.weights_x, self.weights_y)
        self.mean_square += self.energy_update * (energy - self.mean_square)
        contrast = max(_CONTRAST_FLOOR, np.sqrt(self.mean_square))
        target = _target_f1(self.tuning, contrast)
        current = np.interp(target, self.f1, self.current, right=np.nan)
        if not np.isfinite(current):
            raise ValueError(
                f"LGN cell {self.tuning.source_index} requested "
                f"{target:.3f} spikes/s F1, "
                f"above the measured current lookup limit of {self.f1[-1]:.3f} spikes/s"
            )
        return impulse * (current / (self.normalization * contrast))


class _ContrastCell:
    def __init__(self, cell, tuning):
        self.cell = cell
        self.tuning = tuning
        self.weights_x, self.weights_y = _spatial_weights(cell.receptive_field)
        self.gain = _gain(tuning, _CONTRAST_GRID) / tuning.linear_f1
        self.reset()

    def reset(self):
        self.linear_tail = np.zeros(self.cell.receptive_field.kernel_duration)
        self.mean_square = 0.0

    def frame_response(self, patch, frame_mean):
        normalized = (patch - frame_mean) / frame_mean
        impulse = self.cell.kernel_response_operator(normalized, 1.0).contrast
        energy = _contrast_energy(normalized, self.weights_x, self.weights_y)
        return impulse, energy

    def gain_at_energy(self, mean_square):
        contrast = max(_CONTRAST_FLOOR, np.sqrt(mean_square))
        if contrast <= _CONTRAST_GRID[-1]:
            return np.interp(contrast, _CONTRAST_GRID, self.gain)
        return _gain(self.tuning, contrast) / self.tuning.linear_f1

    def readout(self, linear, mean_square):
        return self.rectify(linear * self.gain_at_energy(mean_square))

    def rectify(self, drive):
        return np.maximum(0.0, self.tuning.spontaneous_rate + drive)


@dataclass
class _SegmentTrace:
    cell: _ContrastCell
    linear: np.ndarray
    mean_square: float
    rates: np.ndarray


class PopulationContrastRate:
    """Read out an existing eccentric LGN RF population without simulating spikes.

    Sample assignments use the population seed, polarity and original source
    indices, so selecting cells or changing their MPI partition keeps their
    tuning. This object owns its state. Reset it before an independent run,
    or keep it and clear the visual space for a blank between segments.
    """

    def __init__(
        self,
        lgn,
        version="A",
        *,
        gain_before_temporal_filter=True,
        contrast_tau_ms=None,
    ):
        if contrast_tau_ms is None:
            contrast_tau_ms = _CONTRAST_TAU_MS
        if not np.isfinite(contrast_tau_ms) or contrast_tau_ms < 0.0:
            raise ValueError(
                "The contrast time constant must be finite and nonnegative"
            )
        self.visual_space = lgn.model.input_space
        self.visual_field = lgn.model.visual_field
        self.pixel_size = lgn.visual_space_resolution_deg
        self.frame_ms = float(self.visual_space.update_interval)
        self.dt = float(lgn.parameters.receptive_field.temporal_resolution)
        self.samples_per_frame = round(self.frame_ms / self.dt)
        self.energy_update = (
            -np.expm1(-self.frame_ms / contrast_tau_ms) if contrast_tau_ms else 1.0
        )
        self.gain_before_temporal_filter = gain_before_temporal_filter
        self.tuning = _population_tunings(lgn, version, self.frame_ms, contrast_tau_ms)
        self._cells = {
            polarity: [
                _ContrastCell(cell, tuning)
                for cell, tuning in zip(group, self.tuning[polarity], strict=True)
            ]
            for polarity, group in lgn.input_cells.items()
        }

    def reset(self):
        """Restore the history of an indefinitely viewed blank screen."""
        for group in self._cells.values():
            for cell in group:
                cell.reset()

    def calculate_rates(self, duration_ms):
        """Advance the input space and return rates for a frame-aligned segment.

        A black or empty frame supplies zero contrast energy. Its output can
        still contain the RF's response to preceding frames.
        """
        visual_space = self.visual_space
        frame_count = duration_ms / self.frame_ms
        if (
            not np.isfinite(frame_count)
            or frame_count < 0
            or not np.isclose(frame_count, round(frame_count), rtol=0.0, atol=1e-8)
        ):
            raise ValueError(
                "Duration must be a nonnegative multiple of the visual frame interval"
            )
        sample_count = round(frame_count) * self.samples_per_frame
        time = self.dt * np.arange(sample_count)
        rates = {
            polarity: np.empty((len(group), sample_count))
            for polarity, group in self._cells.items()
        }
        # Initialize these segment buffers from the history and retain their
        # unconsumed RF tail for the next presentation.
        traces = [
            _SegmentTrace(
                cell,
                np.pad(cell.linear_tail, (0, sample_count)),
                cell.mean_square,
                rates[polarity][index],
            )
            for polarity, group in self._cells.items()
            for index, cell in enumerate(group)
        ]
        for start in range(0, sample_count, self.samples_per_frame):
            visual_space.update()
            stop = start + self.samples_per_frame
            frame_mean = (
                float(visual_space.view(self.visual_field, self.pixel_size).mean())
                if visual_space.content
                else 0.0
            )
            for trace in traces:
                cell = trace.cell
                energy = 0.0
                if frame_mean > 0.0:
                    patch = visual_space.view(cell.cell.visual_region, self.pixel_size)
                    impulse, energy = cell.frame_response(patch, frame_mean)
                trace.mean_square += self.energy_update * (energy - trace.mean_square)
                if frame_mean > 0.0:
                    # Scaling this frame's whole impulse is equivalent to scaling
                    # every spatial projection before its temporal filter.
                    if self.gain_before_temporal_filter:
                        impulse = impulse * cell.gain_at_energy(trace.mean_square)
                    for sample in range(start, stop):
                        trace.linear[sample : sample + impulse.size] += impulse
                drive = trace.linear[start:stop]
                if self.gain_before_temporal_filter:
                    trace.rates[start:stop] = cell.rectify(drive)
                else:
                    trace.rates[start:stop] = cell.readout(drive, trace.mean_square)

        for trace in traces:
            trace.cell.linear_tail = trace.linear[sample_count:].copy()
            trace.cell.mean_square = trace.mean_square
        return ContrastRateResponse(time, rates)
