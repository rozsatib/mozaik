import json
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
from parameters import ParameterSet
import pytest
from scipy.optimize import brentq
from scipy.signal import lfilter

from mozaik.models.vision import cai97
from mozaik.models.vision.lgn_contrast import load_current_calibration
from mozaik.models.vision.spatiotemporalfilter import (
    EccentricityDependentSpatioTemporalFilterRetinaLGN,
    KernelResponseOperator,
    SpatioTemporalFilterRetinaLGN,
    SpatioTemporalReceptiveField,
)
from mozaik.space import VisualRegion, VisualSpace
from tests.models.vision.test_eccentricity_spatiotemporalfilter import (
    _rf_only_component,
)

_FRAME_MS = 3.5
_POLARITIES = ("X_ON", "X_OFF")


def _rate_model(version="A", **readout_options):
    visual_space = VisualSpace(
        ParameterSet({"update_interval": _FRAME_MS, "background_luminance": 45.0})
    )
    visual_field = VisualRegion(0.0, 0.0, 16.0, 14.0)
    lgn = object.__new__(EccentricityDependentSpatioTemporalFilterRetinaLGN)
    lgn.model = SimpleNamespace(
        input_space=visual_space,
        visual_field=visual_field,
        parameters=ParameterSet({"pynn_seed": 936395}),
    )
    lgn.parameters = ParameterSet(
        {"receptive_field": {"temporal_resolution": _FRAME_MS}}
    )
    lgn.visual_space_resolution_deg = 0.125
    lgn.input_cells = {}
    lgn.population_plan = {}
    lgn.sheets = {}
    for polarity, sign in zip(_POLARITIES, (1.0, -1.0)):
        rf = SpatioTemporalReceptiveField(
            cai97.stRF_2d,
            ParameterSet(
                {
                    "Ac": 1.0,
                    "As": 0.024588,
                    "sigma_c": 0.381488,
                    "sigma_s": 2.253145,
                    "K1": 1.0,
                    "K2": 0.214140,
                    "c1": 1.323375,
                    "c2": 2.692420,
                    "t1": -117.727302,
                    "t2": -2195.226391,
                    "n1": 197.012103,
                    "n2": 6190.246091,
                    "td": 6.384194,
                    "subtract_mean": False,
                }
            ),
            12.0,
            12.0,
            200.0,
            polarity=sign,
        )
        rf.quantize(0.125, 0.125, _FRAME_MS, use_factorization=True)
        lgn.input_cells[polarity] = [
            SimpleNamespace(
                receptive_field=rf,
                kernel_response_operator=KernelResponseOperator(rf),
                visual_region=VisualRegion(0.0, 0.0, rf.width, rf.height),
            )
        ]
        lgn.population_plan[polarity] = {"source_indices": np.array([4])}
        lgn.sheets[polarity] = SimpleNamespace(pop=SimpleNamespace(_mask_local=[True]))
    return lgn.create_contrast_rate_model(version, **readout_options), lgn.input_cells


class _Grating:
    """Analytic opaque stimulus on the same pixel centres as the sampled RF."""

    transparent = False
    is_visible = True

    def __init__(self, tuning, contrast, grating_frames):
        self.tuning = tuning
        self.contrast = contrast
        self.grating_frames = grating_frames
        self.frame = -1

    def update(self):
        self.frame += 1

    def display(self, region, pixel_size):
        nx = round(region.size_x / pixel_size)
        ny = round(region.size_y / pixel_size)
        if self.frame >= self.grating_frames:
            return np.full((ny, nx), 45.0)
        phase = 2 * np.pi * self.tuning.preferred_tf_hz * self.frame * _FRAME_MS / 1000
        x = (np.arange(nx) + 0.5 - nx / 2) * pixel_size + region.location_x
        pattern = np.cos(2 * np.pi * self.tuning.preferred_sf_cpd * x - phase)
        # A non-background mean exercises normalization in this renderer.
        return np.broadcast_to(50.0 * (1.0 + self.contrast * pattern), (ny, nx))


@pytest.mark.parametrize("version", ["A", "B"])
@pytest.mark.parametrize("gain_before_temporal_filter", [False, True])
def test_population_contrast_carries_rf_and_energy_state_through_blank(
    version, gain_before_temporal_filter
):
    model, _ = _rate_model(
        version, gain_before_temporal_filter=gain_before_temporal_filter
    )
    visual_space = model.visual_space
    preferred = model.tuning["X_ON"][0]
    assert preferred.source_index == 4
    visual_space.add_object("stimulus", _Grating(preferred, 0.4, grating_frames=40))
    continuous = model.calculate_rates(280.0)

    model.reset()
    visual_space.clear()
    visual_space.add_object("stimulus", _Grating(preferred, 0.4, grating_frames=40))
    grating = model.calculate_rates(140.0)
    visual_space.clear()
    blank = model.calculate_rates(140.0)
    assert len(blank.times_ms) == 40
    for polarity, spontaneous_rate in zip(_POLARITIES, (17.0, 8.0)):
        blank_rates = blank.rates_spikes_per_s[polarity][0]
        assert np.any(blank_rates != spontaneous_rate)
        expected = continuous.rates_spikes_per_s[polarity][0]
        actual = np.r_[grating.rates_spikes_per_s[polarity][0], blank_rates]
        np.testing.assert_array_equal(actual, expected)

    model.reset()
    blank = model.calculate_rates(140.0)
    for polarity, spontaneous_rate in zip(_POLARITIES, (17.0, 8.0)):
        np.testing.assert_array_equal(
            blank.rates_spikes_per_s[polarity], spontaneous_rate
        )


@pytest.mark.parametrize(
    "placement,tau_ms", [(False, 25.0), (None, 25.0), (True, 0.0), (True, 50.0)]
)
def test_population_contrast_rate_matches_direct_convolution_and_rectification(
    placement, tau_ms
):
    options = (
        {}
        if placement is None
        else dict(gain_before_temporal_filter=placement, contrast_tau_ms=tau_ms)
    )
    model, input_cells = _rate_model(**options)
    pre_filter = placement is not False
    visual_space = model.visual_space
    tuning = model.tuning["X_OFF"][0]
    stimulus = _Grating(tuning, 0.3, grating_frames=200)
    visual_space.add_object("stimulus", stimulus)
    rates = model.calculate_rates(350.0).rates_spikes_per_s["X_OFF"][0]

    cell = input_cells["X_OFF"][0]
    rf = cell.receptive_field
    kernel = rf.as_dense()
    kernel -= kernel.mean(axis=(0, 1))
    x_phase = np.exp(2j * np.pi * tuning.preferred_sf_cpd * rf.x_coordinates)
    t_phase = np.exp(-2j * np.pi * tuning.preferred_tf_hz * rf.time_points / 1000)
    linear_f1 = abs(np.einsum("ijt,j,t->", kernel, x_phase, t_phase))
    assert tuning.linear_f1 == pytest.approx(linear_f1, rel=1e-12)

    weights = np.exp(
        -0.5
        * (rf.x_coordinates**2 + rf.y_coordinates[:, None] ** 2)
        / rf.func_params.sigma_c**2
    )
    weights /= weights.sum()
    linear = np.zeros(len(rates) + rf.kernel_duration)
    expected = []
    energy = 0.0
    decay = np.exp(-_FRAME_MS / tau_ms) if tau_ms else 0.0
    baseline = tuning.spontaneous_rate
    for index in range(len(rates)):
        stimulus.frame = index
        mean = stimulus.display(model.visual_field, model.pixel_size).mean()
        contrast = stimulus.display(cell.visual_region, model.pixel_size) / mean - 1
        impulse = np.einsum("ijt,ij->t", kernel, contrast)
        energy = decay * energy + (1 - decay) * 2 * np.sum(weights * contrast**2)
        c = max(0.02, np.sqrt(energy))
        target = tuning.r_opt / (1 + (tuning.c50 / c) ** tuning.n)

        def f1_error(amplitude):
            alpha = np.arcsin(min(1.0, baseline / amplitude))
            return (
                amplitude * (0.5 + (alpha + np.sin(alpha) * np.cos(alpha)) / np.pi)
                - target
            )

        amplitude = brentq(f1_error, target, 2 * target)
        gain = amplitude / (linear_f1 * c)
        linear[index : index + rf.kernel_duration] += (
            impulse * gain if pre_filter else impulse
        )
        drive = linear[index] if pre_filter else linear[index] * gain
        expected.append(max(0.0, baseline + drive))

    np.testing.assert_allclose(rates, expected, rtol=2e-4, atol=1e-4)


@pytest.mark.parametrize(
    "version,original,calibrated",
    [
        (
            "A",
            (0.886, 3.940, 0.341),
            (0.8895136689859311, 3.8491919237533088, 0.37673265752730495),
        ),
        (
            "B",
            (1.345, 3.929, 0.349),
            (1.339562216852332, 3.8389000472132935, 0.3839065222331176),
        ),
    ],
)
def test_50_ms_rate_model_uses_the_matching_population(version, original, calibrated):
    standard, _ = _rate_model(version)
    validated, _ = _rate_model(version, contrast_tau_ms=50)
    assert validated.energy_update == pytest.approx(-np.expm1(-_FRAME_MS / 50))
    old_k, old_mu, old_sigma = original
    new_k, new_mu, new_sigma = calibrated
    for polarity in _POLARITIES:
        before, after = standard.tuning[polarity][0], validated.tuning[polarity][0]
        assert after.c50 == pytest.approx(before.c50 * new_k / old_k)
        assert (after.source_index, after.n) == (before.source_index, before.n)
        original_normal_draw = (np.log(before.r_opt) - old_mu) / old_sigma
        assert after.r_opt == pytest.approx(
            np.exp(new_mu + new_sigma * original_normal_draw)
        )


def _spiking_component(calibration=None):
    component = _rf_only_component(
        {polarity: np.zeros((2, 1)) for polarity in _POLARITIES},
        temporal_resolution=_FRAME_MS,
        visual_space_pixel_size_deg=0.025,
    )
    component.model.visual_field = VisualRegion(0.0, 0.0, 16.0, 20.0)
    component.model.sim = SimpleNamespace(get_time_step=lambda: 0.1)
    component.model.parameters["reset"] = False
    component.model.parameters["store_stimuli"] = True
    if calibration is None:
        calibration = load_current_calibration()["temporal_compensation"]
    component.parameters.population_contrast = "A"
    component.parameters.cell.model = calibration["provenance"]["cell_model"]
    component.parameters.cell.params = ParameterSet(
        calibration["provenance"]["cell_params"]
    )
    component.parameters.noise = ParameterSet(calibration["provenance"]["noise"])
    component.parameters.temporal_compensation = ParameterSet(calibration)
    # This fixture uses shorter RFs, while keeping the fitted spiking operating point.
    component.parameters.temporal_compensation.provenance = ParameterSet(
        component._temporal_compensation_provenance()
    )
    component._initialize_temporal_compensation()
    component._initialize_population_contrast()
    return component


def test_archived_current_lookup_retains_its_original_amplitude_calibration():
    archived = files("mozaik.models.vision").joinpath(
        "data/lgn_x_contrast_current_calibration_historical.json"
    )
    calibration = json.loads(archived.read_text(encoding="utf8"))
    component = _spiking_component(calibration["temporal_compensation"])
    legacy = component.create_contrast_rate_model()
    calibrated = component.create_contrast_rate_model(contrast_tau_ms=50)
    for polarity in _POLARITIES:
        assert (
            component.population_contrast_tuning[polarity]
            == calibrated.tuning[polarity]
        )
        assert calibrated.tuning[polarity][0].r_opt == legacy.tuning[polarity][0].r_opt


class _FlashSequence:
    transparent = False
    is_visible = True

    def __init__(self, contrasts):
        self.contrasts = contrasts
        self.frame = -1
        self.n_frames = len(contrasts)

    def update(self):
        self.frame += 1

    def display(self, region, pixel_size):
        nx = int(np.ceil(region.size_x / pixel_size))
        ny = int(np.ceil(region.size_y / pixel_size))
        x = (np.arange(nx) + 0.5 - nx / 2) * pixel_size + region.location_x
        return np.broadcast_to(
            45 * (1 + self.contrasts[self.frame] * np.cos(2 * np.pi * 0.5 * x)),
            (ny, nx),
        )


def test_spiking_contrast_continues_across_presentations_and_blank(monkeypatch):
    whole, split = _spiking_component(), _spiking_component()
    recorded = []
    monkeypatch.setattr(
        SpatioTemporalFilterRetinaLGN,
        "inject_currents",
        lambda self, currents, duration, offset: recorded.append((offset, currents)),
    )
    on, blank = [0.65] * 8, [0.0] * 5
    frame_ms = whole.model.input_space.update_interval
    stimulus = _FlashSequence(on + blank + on)
    whole.model.input_space.add_object("flash", stimulus)
    display = whole.process_input(
        whole.model.input_space, stimulus, stimulus.n_frames * frame_ms
    )
    assert len(display) == stimulus.n_frames

    visual_space = split.model.input_space
    for i, sequence in enumerate((on, blank, on)):
        visual_space.clear()
        offset = sum(map(len, (on, blank, on)[:i])) * frame_ms
        if i == 1:
            split.provide_null_input(visual_space, len(blank) * frame_ms, offset)
        else:
            short = _FlashSequence(sequence)
            visual_space.add_object("flash", short)
            split.process_input(visual_space, short, len(on) * frame_ms, offset)

    assert [offset for offset, _ in recorded] == [
        0,
        0,
        len(on) * frame_ms,
        (len(on) + len(blank)) * frame_ms,
    ]
    for polarity in _POLARITIES:
        actual = np.concatenate(
            [traces[polarity][0]["amplitudes"] for _, traces in recorded[1:]]
        )
        expected = recorded[0][1][polarity][0]["amplitudes"]
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
        cell = split.input_cells[polarity][0]
        assert cell.population_contrast_gain.mean_square > 0
        assert np.any(cell.filter_state.contrast != 0)
    assert not split.__dict__.get("internal_stimulus_cache")


def test_spiking_current_matches_direct_convolution_and_single_compensation(
    monkeypatch,
):
    component = _spiking_component()
    visual_space = component.model.input_space
    stimulus = _FlashSequence([0.75] * 12)
    visual_space.add_object("flash", stimulus)
    currents = []
    monkeypatch.setattr(
        SpatioTemporalFilterRetinaLGN,
        "inject_currents",
        lambda self, traces, duration, offset: currents.append(traces),
    )
    frame_ms = visual_space.update_interval
    component.process_input(visual_space, stimulus, stimulus.n_frames * frame_ms)
    n_samples = round(stimulus.n_frames * frame_ms / _FRAME_MS)
    cell = component.input_cells["X_ON"][0]
    rf = cell.receptive_field
    tuning = component.population_contrast_tuning["X_ON"][0]
    kernel = rf.as_dense()
    contrast_rf = kernel - kernel.mean(axis=(0, 1))
    luminance_rf = kernel.sum(axis=(0, 1))
    weights = np.exp(
        -(rf.x_coordinates**2 + rf.y_coordinates[:, None] ** 2)
        / (2 * rf.func_params.sigma_c**2)
    )
    weights /= weights.sum()
    lookup = load_current_calibration()["f1_to_current"]["X_ON"]
    background = visual_space.background_luminance
    stimulus.frame = 0
    patch = stimulus.display(cell.visual_region, rf.spatial_resolution)
    frame_mean = stimulus.display(
        component.model.visual_field, rf.spatial_resolution
    ).mean()
    normalized = (patch - frame_mean) / frame_mean
    energy = 2 * np.sum(weights * normalized**2)
    contrast_impulse = np.einsum("ijt,ij->t", contrast_rf, normalized)
    luminance_impulse = luminance_rf * (patch.mean() - background)
    contrast = np.zeros(n_samples + rf.kernel_duration)
    luminance = np.full_like(contrast, background * luminance_rf.sum())
    for start in range(0, n_samples, cell.update_factor):
        elapsed = (start + cell.update_factor) * _FRAME_MS
        c = max(0.02, np.sqrt(energy * (1 - np.exp(-elapsed / 50))))
        target = tuning.r_opt / (1 + (tuning.c50 / c) ** tuning.n)
        amplitude = np.interp(
            target, lookup["target_f1_hz"], lookup["current_amplitude_nA"]
        )
        for sample in range(start, start + cell.update_factor):
            window = slice(sample, sample + rf.kernel_duration)
            contrast[window] += contrast_impulse * amplitude / (c * tuning.linear_f1)
            luminance[window] += luminance_impulse
    nlg = cell.gain_control.non_linear_gain
    scaler = component.parameters.linear_scaler
    blank = scaler * cell.gain_function(
        background * luminance_rf.sum(), nlg.luminance_gain, nlg.luminance_scaler
    )
    total = contrast + scaler * cell.gain_function(
        luminance, nlg.luminance_gain, nlg.luminance_scaler
    )
    comp = component.parameters.temporal_compensation.X_ON
    expected = blank + lfilter(comp.b, comp.a, total[:n_samples] - blank)
    actual = scaler * currents[0]["X_ON"][0]["amplitudes"]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)


def test_spiking_lookup_requires_its_measured_operating_point():
    component = _spiking_component()
    component.parameters.noise.X_OFF.stdev += 0.1
    with pytest.raises(ValueError, match="lookup was measured for a different noise"):
        component._initialize_population_contrast()
