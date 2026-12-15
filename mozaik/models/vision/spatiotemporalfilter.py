# encoding: utf-8
r"""
Retina/LGN model based on that developed by Jens Kremkow (CNRS-INCM/ALUF)
"""

import pylab
import numpy
import os.path
import pickle
import mozaik
import numbers
from decimal import Decimal, ROUND_FLOOR
from pyNN import space
from mozaik.models.vision import cai97, lgn_temporal_scales
from mozaik.models.vision.rf_parameterization import (
    resolve_cai97_cell_parameters,
    validate_rf_parameterization,
)
from mozaik.models.vision.topography import RadiallySymmetricLGNTopography
from mozaik.space import VisualSpace, VisualRegion
from mozaik.core import SensoryInputComponent
from mozaik.sheets.vision import RetinalInhomogeneousDiskSheet, RetinalUniformSheet
from mozaik.sheets.vision import VisualCorticalUniformSheet
from mozaik.tools.mozaik_parametrized import MozaikParametrized
from mozaik.tools.pyNN import *
from parameters import ParameterSet
from builtins import zip
from collections import OrderedDict
from dataclasses import dataclass
import copy
from scipy.signal import lfilter, lfilter_zi
from scipy.special import ndtri

logger = mozaik.getMozaikLogger()


_DEBUG_LEGACY_LUMINANCE_NORMALIZATION_WARNING = (
    "TEMPORARY DEBUG ONLY: debug_legacy_luminance_normalization=True restores "
    "the known-buggy legacy spatial-mean luminance response. It must not be "
    "used for production simulations, calibration, or accepted model results."
)

_DEBUG_HISTORICAL_CAI97_RF_WARNING = (
    "TEMPORARY DEBUG ONLY: debug_historical_cai97_receptive_field=True replaces "
    "the eccentric RF family with the historical Cai97 family while mapping "
    "selected cells to the same nominal SF/TF targets. Normalization is historical "
    "unless rf_scaler_historical_normalization_units converts scalers for "
    "sample-count normalization. It must not be used for production simulations, "
    "calibration, or accepted model results."
)

_HISTORICAL_CAI97_RF_PARAMETERS = {
    "Ac": 0.00052060,
    "As": 0.00002336,
    "K1": 3.0,
    "K2": 0.37,
    "c1": 0.61471462,
    "c2": 0.22824534 * 2.0 / 3.0,
    "t1": -44.87613346,
    "t2": -93.08789616 / (2.0 / 3.0),
    "n1": 46.84962684,
    "n2": 44.70041180,
    "td": 8.86454539,
    "sigma_c": 0.10780073,
    "sigma_s": 0.48911512,
    "subtract_mean": False,
}
_HISTORICAL_T_LSC_OFFSET_HZ = 2.5396758618754514
_HISTORICAL_T_LSC_SLOPE_HZ = 1.9677575087817103
_ECCENTRIC_RF_REFERENCE_PREFERRED_TF_HZ = 5.401611328125


_CAI97_RF_NUMERIC_PARAMETERS = (
    "Ac",
    "As",
    "K1",
    "K2",
    "c1",
    "c2",
    "n1",
    "n2",
    "t1",
    "t2",
    "td",
    "sigma_c",
    "sigma_s",
)


def _round_down_to_two_significant_digits(value):
    """Round a positive finite value downward to two significant digits."""

    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not numpy.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError("value must be positive and finite")
    decimal_value = Decimal(str(value))
    quantum = Decimal(1).scaleb(decimal_value.adjusted() - 1)
    return float(decimal_value.quantize(quantum, rounding=ROUND_FLOOR))


def _sample_lgn_positions(
    topography,
    number,
    rng,
    minimum_eccentricity_deg=0.0,
):
    """Sample fixed-count Cartesian RF centres from an annular area density."""

    maximum_eccentricity = topography.max_eccentricity_deg
    if (
        isinstance(minimum_eccentricity_deg, bool)
        or not isinstance(minimum_eccentricity_deg, numbers.Real)
        or not numpy.isfinite(minimum_eccentricity_deg)
        or minimum_eccentricity_deg < 0.0
        or minimum_eccentricity_deg >= maximum_eccentricity
    ):
        raise ValueError(
            "minimum_eccentricity_deg must be finite and satisfy "
            "0 <= minimum_eccentricity_deg < E_max"
        )
    if minimum_eccentricity_deg == 0.0:
        # Retain the original expression and density reference so seeded disk
        # runs produce exactly the same proposals as before annular support.
        maximum_density = topography.relative_density_at_eccentricity(
            topography.user_cap_eccentricity_deg
            if topography.user_cap_eccentricity_deg is not None
            else 0.0
        )
    else:
        maximum_density = topography.relative_density_at_eccentricity(
            minimum_eccentricity_deg
        )
    accepted_x = []
    accepted_y = []
    accepted_count = 0

    while accepted_count < number:
        remaining = number - accepted_count
        proposal_count = max(1024, 2 * remaining)
        uniform_radius = rng.uniform(size=proposal_count)
        uniform_angle = rng.uniform(size=proposal_count)
        uniform_acceptance = rng.uniform(size=proposal_count)

        if minimum_eccentricity_deg == 0.0:
            radius = maximum_eccentricity * numpy.sqrt(uniform_radius)
        else:
            radius = numpy.sqrt(
                minimum_eccentricity_deg**2
                + (maximum_eccentricity**2 - minimum_eccentricity_deg**2)
                * uniform_radius
            )
        angle = 2.0 * numpy.pi * uniform_angle - numpy.pi
        density = topography.relative_density_at_eccentricity(radius)
        accepted = uniform_acceptance < density / maximum_density
        accepted_indices = numpy.flatnonzero(accepted)[:remaining]
        accepted_x.append(radius[accepted_indices] * numpy.cos(angle[accepted_indices]))
        accepted_y.append(radius[accepted_indices] * numpy.sin(angle[accepted_indices]))
        accepted_count += len(accepted_indices)

    positions = numpy.vstack(
        (
            numpy.concatenate(accepted_x),
            numpy.concatenate(accepted_y),
        )
    )
    if positions.shape != (2, number):
        raise AssertionError(
            "LGN position sampling did not produce the requested count"
        )
    radii = numpy.hypot(positions[0], positions[1])
    if numpy.any(radii < minimum_eccentricity_deg) or numpy.any(
        radii >= maximum_eccentricity
    ):
        raise AssertionError(
            "LGN position sampling produced a point outside the annulus"
        )
    return positions


def _sample_truncated_lognormal_scales(
    number, mu, sigma, lower_quantile, upper_quantile, rng
):
    """Sample a log-normal distribution conditioned on a CDF interval."""

    quantiles = rng.uniform(lower_quantile, upper_quantile, size=number)
    return numpy.exp(mu + sigma * ndtri(quantiles))


def _temporal_scale_rngs(pynn_seed):
    """Return deterministic private ON/OFF streams derived from ``pynn_seed``."""

    # The fixed stream tag isolates temporal-scale sampling from PyNN's shared
    # RNG state while retaining pynn_seed as the sole source of randomness.

    # TODO: once the seed-separation refactor is merged into this branch,
    # set this using model_seed!!! and remove this comment.
    seed_sequence = numpy.random.SeedSequence([int(pynn_seed), 0x4C474E54])
    return tuple(
        numpy.random.RandomState(int(child.generate_state(1, dtype=numpy.uint32)[0]))
        for child in seed_sequence.spawn(2)
    )


def _center_sigma_rngs(pynn_seed):
    """Return deterministic private ON/OFF streams derived from ``pynn_seed``."""

    # The stream tag differs from the temporal-scale one so that RF centre-size
    # sampling is independent both of PyNN's shared RNG state and of the
    # temporal-scale draws, while pynn_seed remains the sole source of
    # randomness.

    # TODO: once the seed-separation refactor is merged into this branch,
    # set this using model_seed!!! and remove this comment.
    seed_sequence = numpy.random.SeedSequence([int(pynn_seed), 0x4C474E53])
    return tuple(
        numpy.random.RandomState(int(child.generate_state(1, dtype=numpy.uint32)[0]))
        for child in seed_sequence.spawn(2)
    )


_ECCENTRICITY_LGN_RF_TYPES = ("X_ON", "X_OFF")


def _sample_eccentricity_lgn_positions_by_type(
    topography, number_per_polarity, minimum_eccentricity_deg, position_seeds
):
    return OrderedDict(
        (
            rf_type,
            _sample_lgn_positions(
                topography,
                number_per_polarity,
                numpy.random.RandomState(seed=position_seeds[index]),
                minimum_eccentricity_deg,
            ),
        )
        for index, rf_type in enumerate(_ECCENTRICITY_LGN_RF_TYPES)
    )


def _sample_eccentricity_lgn_center_sigmas_by_type(
    topography,
    eccentricities_by_type,
    pynn_seed,
    center_size_log10_residual_sd,
    center_size_truncation_sd,
):
    rngs = _center_sigma_rngs(pynn_seed)
    return OrderedDict(
        (
            rf_type,
            numpy.asarray(
                topography.sample_center_sigma_deg(
                    eccentricities_by_type[rf_type],
                    rng,
                    center_size_log10_residual_sd,
                    center_size_truncation_sd,
                ),
                dtype=float,
            ),
        )
        for rf_type, rng in zip(_ECCENTRICITY_LGN_RF_TYPES, rngs)
    )


def _sample_eccentricity_lgn_temporal_scales_by_type(
    number_per_polarity,
    pynn_seed,
    temporal_scale_distribution,
    mode="lognormal",
    scale=1.0,
):
    if not numpy.isfinite(scale) or scale <= 0.0:
        raise ValueError("temporal_scale must be positive and finite")
    if mode == "constant":
        return OrderedDict(
            (rf_type, numpy.full(number_per_polarity, scale))
            for rf_type in _ECCENTRICITY_LGN_RF_TYPES
        )
    rngs = _temporal_scale_rngs(pynn_seed)
    if temporal_scale_distribution is None or mode in ("uniform", "custom"):
        return OrderedDict(
            (
                rf_type,
                scale * lgn_temporal_scales.sample(number_per_polarity, rng, mode),
            )
            for rf_type, rng in zip(_ECCENTRICITY_LGN_RF_TYPES, rngs)
        )
    # Preserve saved eccentricity profiles that explicitly specify a distribution.
    if mode != "lognormal":
        raise ValueError(
            "temporal_scale_mode must be 'lognormal', 'uniform' or 'custom'"
        )
    return OrderedDict(
        (
            rf_type,
            scale
            * _sample_truncated_lognormal_scales(
                number_per_polarity,
                temporal_scale_distribution.mu,
                temporal_scale_distribution.sigma,
                temporal_scale_distribution.lower_quantile,
                temporal_scale_distribution.upper_quantile,
                rng,
            ),
        )
        for rf_type, rng in zip(_ECCENTRICITY_LGN_RF_TYPES, rngs)
    )


def sample_eccentricity_lgn_population_plan(
    topography,
    number_per_polarity,
    minimum_eccentricity_deg,
    position_seeds,
    pynn_seed,
    temporal_scale_distribution,
    center_size_log10_residual_sd,
    center_size_truncation_sd,
    temporal_scale_mode="lognormal",
    temporal_scale=1.0,
):
    """Sample an eccentricity-dependent LGN plan without creating neurons."""

    if len(position_seeds) != len(_ECCENTRICITY_LGN_RF_TYPES):
        raise ValueError("position_seeds must contain one seed per LGN polarity")
    if (
        isinstance(number_per_polarity, bool)
        or not isinstance(number_per_polarity, numbers.Integral)
        or number_per_polarity <= 0
    ):
        raise ValueError("number_per_polarity must be an integer greater than zero")

    positions_by_type = _sample_eccentricity_lgn_positions_by_type(
        topography,
        number_per_polarity,
        minimum_eccentricity_deg,
        position_seeds,
    )
    eccentricities_by_type = OrderedDict(
        (
            rf_type,
            numpy.hypot(positions_by_type[rf_type][0], positions_by_type[rf_type][1]),
        )
        for rf_type in _ECCENTRICITY_LGN_RF_TYPES
    )
    center_sigmas_by_type = _sample_eccentricity_lgn_center_sigmas_by_type(
        topography,
        eccentricities_by_type,
        pynn_seed,
        center_size_log10_residual_sd,
        center_size_truncation_sd,
    )
    temporal_scales_by_type = _sample_eccentricity_lgn_temporal_scales_by_type(
        number_per_polarity,
        pynn_seed,
        temporal_scale_distribution,
        temporal_scale_mode,
        temporal_scale,
    )

    plan = OrderedDict()
    for rf_type in _ECCENTRICITY_LGN_RF_TYPES:
        values = {
            "positions_deg": numpy.asarray(positions_by_type[rf_type], dtype=float),
            "eccentricities_deg": numpy.asarray(
                eccentricities_by_type[rf_type], dtype=float
            ),
            "center_sigmas_deg": numpy.asarray(
                center_sigmas_by_type[rf_type], dtype=float
            ),
            "temporal_scales": numpy.asarray(
                temporal_scales_by_type[rf_type], dtype=float
            ),
            "source_indices": numpy.arange(number_per_polarity, dtype=numpy.int64),
        }
        for array in values.values():
            array.setflags(write=False)
        plan[rf_type] = values
    return plan


def sample_uniform_lgn_population_plan(
    size,
    density,
    center_sigma,
    position_seeds,
    pynn_seed,
    temporal_scale_distribution,
    temporal_scale_mode="constant",
    temporal_scale=1.0,
    positions_by_type=None,
):
    """Plan uniform rectangular populations with independently assigned RF timescales.

    Density is the number of cells per square degree, separately for ON and OFF.
    A scale greater than one slows the configured temporal RF prototype.
    """
    size = numpy.asarray(size, dtype=float)
    if (
        size.shape != (2,)
        or not numpy.all(numpy.isfinite(size))
        or numpy.any(size <= 0)
    ):
        raise ValueError("spatial_layout.size must contain two positive finite sizes")
    if not numpy.isfinite(density) or density <= 0:
        raise ValueError("spatial_layout.density must be positive and finite")
    number = int(numpy.prod(size) * density)
    if number < 1:
        raise ValueError("uniform layout must contain at least one cell per polarity")
    if positions_by_type is None and len(position_seeds) != len(
        _ECCENTRICITY_LGN_RF_TYPES
    ):
        raise ValueError("position_seeds must contain one seed per LGN polarity")
    if not numpy.isfinite(center_sigma) or center_sigma <= 0:
        raise ValueError("uniform RF center sigma must be positive and finite")
    temporal_scales = _sample_eccentricity_lgn_temporal_scales_by_type(
        number,
        pynn_seed,
        temporal_scale_distribution,
        temporal_scale_mode,
        temporal_scale,
    )
    plan = OrderedDict()
    for index, rf_type in enumerate(_ECCENTRICITY_LGN_RF_TYPES):
        if positions_by_type is None:
            positions = numpy.random.RandomState(position_seeds[index]).uniform(
                -size[:, None] / 2, size[:, None] / 2, size=(2, number)
            )
        else:
            positions = numpy.array(positions_by_type[rf_type], dtype=float, copy=True)
            if positions.shape != (2, number) or not numpy.all(
                numpy.isfinite(positions)
            ):
                raise ValueError(
                    "uniform sheet positions must be finite with shape (2, N)"
                )
            if numpy.any(numpy.abs(positions) > size[:, None] / 2):
                raise ValueError(
                    "uniform sheet positions must lie inside its rectangle"
                )
        values = {
            "positions_deg": positions,
            "eccentricities_deg": numpy.hypot(*positions),
            "center_sigmas_deg": numpy.full(number, center_sigma),
            "temporal_scales": temporal_scales[rf_type],
            "source_indices": numpy.arange(number, dtype=numpy.int64),
        }
        for array in values.values():
            array.setflags(write=False)
        plan[rf_type] = values
    return plan


def meshgrid3D(x, y, z):
    r"""A slimmed-down version of http://www.scipy.org/scipy/numpy/attachment/ticket/966/meshgrid.py"""
    x = numpy.asarray(x)
    y = numpy.asarray(y)
    z = numpy.asarray(z)
    mult_fact = numpy.ones((len(x), len(y), len(z)))
    nax = numpy.newaxis
    return (
        x[:, nax, nax] * mult_fact,
        y[nax, :, nax] * mult_fact,
        z[nax, nax, :] * mult_fact,
    )


class SpatioTemporalReceptiveField(object):
    r"""
    Implements spatio-temporal receptive field.

    Parameters
    ----------

    func : function
        should be a function of x, y, t, and a ParameterSet object

    func_params : ParameterSet
        ParameterSet that is passed to `func`.

    width : float (degrees)
        x-dimension size

    height : float (degrees)
        y-dimension size

    duration : float (ms)
        length of the temporal axis of the RF

    polarity : float
        Receptive-field sign. Must be either 1 for ON or -1 for OFF.

    Notes
    -----

    Coordinates x = 0 and y = 0 are at the centre of the spatial kernel.
    A factorized RF stores ``K(x, y, t) = sum_i S_i(x, y) T_i(t)``. Each
    spatial factor is either a 2-D array or a pair of 1-D axis factors.

    """

    def __init__(self, func, func_params, width, height, duration, polarity=1.0):
        self.func = func
        self.func_params = func_params
        self.width = float(width)
        self.height = float(height)
        self.duration = float(duration)
        self.polarity = float(polarity)
        if self.polarity not in (-1.0, 1.0):
            raise ValueError("polarity must be either -1 or 1")
        self.kernel = None
        self.factors = None
        self.shape = None
        self.x_coordinates = None
        self.y_coordinates = None
        self.time_points = None
        self.normalization_denominator = None
        self.spatial_resolution = numpy.inf
        self.temporal_resolution = numpy.inf

    def quantize(self, dx, dy, dt, use_factorization=False):
        r"""
        Quantizes the the receptive field.

        Parameters
        ----------

        dx : float
            Difference between pixel positions along the x axis.

        dy : float
            Difference between pixel positions along the y axis.

        dt : float
            Difference between timesteps.

        use_factorization : bool
            If True and ``func`` exposes a callable ``factorize`` attribute,
            store its spatial/temporal factors instead of evaluating a dense
            kernel. Callables without that attribute retain the dense path.

        Notes
        -----

        If `dx` does not
        divide exactly into the width, then the actual width will be slightly
        larger than the nominal width. `dx` and `dy` should be in degrees and `dt` in ms.


        """
        assert dx == dy  # For now, at least
        nx = int(numpy.ceil(self.width / dx))
        ny = int(numpy.ceil(self.height / dy))
        nt = int(numpy.ceil(self.duration / dt))
        width = nx * dx
        height = ny * dy
        duration = nt * dt
        # x and y are the coordinates of the centre of each pixel
        # I use linspace instead of arange as arange sometimes can return inconsistent number of elements
        # (must have something to do with rounding errors)
        # x = numpy.arange(0.0, width, dx)  + dx/2.0 - width/2.0
        # y = numpy.arange(0.0, height, dy) + dy/2.0 - height/2.0

        x = numpy.linspace(0.0, width - dx, nx) + dx / 2.0 - width / 2.0
        y = numpy.linspace(0.0, height - dy, ny) + dx / 2.0 - height / 2.0

        # t is the time at the beginning of each timestep
        t = numpy.arange(0.0, duration, dt)
        self.shape = (ny, nx, nt)
        self.x_coordinates = x
        self.y_coordinates = y
        self.time_points = t
        self.normalization_denominator = nx * ny * nt

        factorizer = getattr(self.func, "factorize", None)
        if use_factorization and callable(factorizer):
            # The general term sequence currently represents the two Cai97
            # centre/surround terms. Supporting more terms keeps the RF
            # representation general without changing its present purpose:
            # reducing receptive-field memory and evaluation work.
            self.factors = self._validate_factors(
                factorizer(y, x, t, self.func_params), self.shape
            )
            self.kernel = None
        else:
            X, Y, T = meshgrid3D(y, x, t)  # x,y are reversed because (x,y) <--> (j,i)
            kernel = self.polarity * self.func(X, Y, T, self.func_params)
            # logger.debug("Created receptive field kernel: width=%gº, height=%gº, duration=%g ms, shape=%s" %
            #                 (width, height, duration, kernel.shape))
            # logger.debug("before normalization: min=%g, max=%g" %
            #                 (kernel.min(), kernel.max()))
            kernel = kernel / (
                self.normalization_denominator
            )  # normalize to make the kernel sum quasi-independent of the quantization
            # logger.debug("  after normalization: min=%g, max=%g, sum=%g" %
            #                 (kernel.min(), kernel.max(), kernel.sum()))
            self.kernel = kernel
            self.factors = None
        self.spatial_resolution = dx
        self.temporal_resolution = dt

    @staticmethod
    def _validate_factors(factors, kernel_shape):
        base_message = (
            "factorize() must return one or more numeric spatial/temporal "
            "factor pairs matching the RF shape"
        )

        def factor_error(number, component):
            return ValueError(
                f"{base_message}; factor {number} has an invalid {component}"
            )

        def validated_array(value, expected_shape, number, component):
            try:
                array = numpy.array(value, dtype=float, copy=True)
            except (TypeError, ValueError) as exc:
                raise factor_error(number, component) from exc
            if array.shape != expected_shape:
                raise factor_error(number, component)
            array.setflags(write=False)
            return array

        try:
            factors = tuple(factors)
        except TypeError as exc:
            raise ValueError(base_message) from exc
        if not factors:
            raise ValueError(base_message)

        validated = []
        for factor_number, factor in enumerate(factors, start=1):
            try:
                spatial, temporal = factor
            except (TypeError, ValueError) as exc:
                raise factor_error(factor_number, "factor structure") from exc

            spatial_is_separable = isinstance(spatial, tuple)
            spatial_values = spatial if spatial_is_separable else (spatial,)
            expected_spatial_shapes = (
                ((kernel_shape[0],), (kernel_shape[1],))
                if spatial_is_separable
                else (kernel_shape[:2],)
            )
            if len(spatial_values) != len(expected_spatial_shapes):
                raise factor_error(factor_number, "spatial component")
            spatial_arrays = tuple(
                validated_array(value, shape, factor_number, "spatial component")
                for value, shape in zip(spatial_values, expected_spatial_shapes)
            )
            temporal = validated_array(
                temporal, kernel_shape[2:], factor_number, "temporal component"
            )
            spatial = spatial_arrays if spatial_is_separable else spatial_arrays[0]
            validated.append((spatial, temporal))
        return tuple(validated)

    @property
    def is_factorized(self):
        return self.factors is not None

    def as_dense(self):
        """Return the quantized receptive field as a dense 3-D array."""

        if self.shape is None:
            raise RuntimeError("receptive field has not been quantized")
        if self.kernel is not None:
            return self.kernel

        kernel = numpy.zeros(self.shape, dtype=float)
        for spatial, temporal in self.factors:
            if isinstance(spatial, tuple):
                spatial = numpy.multiply.outer(*spatial)
            kernel += spatial[:, :, numpy.newaxis] * temporal
        return self.polarity * kernel / self.normalization_denominator

    @property
    def kernel_duration(self):
        r"""
        Returns the temporal duration of the quantized kernel.

        Notes
        -----

        This relies on the kernel having been quantized. If not, accessing this will raise an error.
        """
        return self.shape[2]

    def __str__(self):
        s = "Receptive field: width=%gº, height=%gº, duration=%g ms" % (
            self.width,
            self.height,
            self.duration,
        )
        if self.shape is not None:
            h, w = self.shape[0:2]
            factorization = (
                "%d factors" % len(self.factors) if self.is_factorized else "dense"
            )
            s += (
                ", quantization=%s, representation=%s, actual width=%gº, "
                "actual_height=%gº."
                % (
                    self.shape,
                    factorization,
                    w * self.spatial_resolution,
                    h * self.spatial_resolution,
                )
            )
        else:
            s += ". Not quantized."
        return s


@dataclass
class KernelResponse:
    r"""
    Receptive-field convolution output split into two components.

    Parameters
    ----------
    contrast : ndarray
        Response of the zero-mean spatial component of the receptive-field
        kernel. This component is normalized by background luminance when
        frames are sampled.

    luminance : ndarray
        Response of the spatially uniform component of the receptive-field
        kernel. It tracks either the mean patch luminance or the frame-wise
        Naka–Rushton drive, depending on the configured luminance gain.
    """

    contrast: numpy.ndarray
    luminance: numpy.ndarray


def _saturate_luminance(luminance, gain, half_saturation):
    return gain * luminance / (luminance + half_saturation)


class KernelResponseOperator:
    r"""Compute contrast and luminance responses for a receptive field.

    The luminance response represents the contribution of the spatially
    uniform part of the receptive field. The contrast response represents the
    remaining spatial variation, whose mean is zero.

    The luminance kernel is the spatial mean of the full kernel. The contrast
    kernel is what remains after subtracting that mean from the full kernel.

    The luminance kernel is multiplied by ``luminance_spatial_scale``: legacy cells
    use 1 to preserve the historical kernel-mean x image-mean calculation, while
    eccentricity-dependent cells use the number of spatial samples to convert
    the kernel mean into a spatial sum, preventing luminance responses from
    artificially decreasing as receptive fields grow.

    Factorized receptive fields are evaluated directly from their factors;
    dense receptive fields use the existing dense calculation.
    """

    def __init__(self, receptive_field, luminance_spatial_scale=1.0):
        if receptive_field.shape is None:
            raise ValueError("receptive field must be quantized")

        self.receptive_field = receptive_field
        self.spatial_shape = receptive_field.shape[:2]
        self.kernel_contrast_component = None

        # Precompute the image-independent coefficients without constructing
        # a dense 3-D kernel.
        if receptive_field.is_factorized:
            self._spatial_factors = tuple(
                spatial for spatial, _ in receptive_field.factors
            )
            normalization = (
                receptive_field.polarity / receptive_field.normalization_denominator
            )
            self._temporal_factors = normalization * numpy.column_stack(
                [temporal for _, temporal in receptive_field.factors]
            )
            self._spatial_means = numpy.array(
                [self._spatial_mean(spatial) for spatial in self._spatial_factors]
            )
            spatial_mean = self._temporal_factors @ self._spatial_means
        else:
            # Dense RF callables retain the legacy precomputed contrast matrix.
            self._spatial_factors = None
            self._temporal_factors = None
            self._spatial_means = None
            spatial_mean = receptive_field.kernel.mean(axis=(0, 1))
            contrast_kernel = receptive_field.kernel - spatial_mean
            self.kernel_contrast_component = contrast_kernel.reshape(
                -1, receptive_field.kernel_duration
            ).T

        # Either representation reduces luminance to a single temporal course.
        self.kernel_luminance_component = float(luminance_spatial_scale) * spatial_mean
        # Operators may be shared by many cells, so keep coefficients immutable.
        for array in (
            self._temporal_factors,
            self._spatial_means,
            self.kernel_contrast_component,
            self.kernel_luminance_component,
        ):
            if array is not None:
                array.setflags(write=False)

    @staticmethod
    def _spatial_mean(spatial):
        if isinstance(spatial, tuple):
            return numpy.prod([axis.mean() for axis in spatial])
        return spatial.mean()

    @staticmethod
    def _spatial_projection(spatial, image):
        if isinstance(spatial, tuple):
            return numpy.dot(numpy.dot(spatial[0], image), spatial[1])
        return numpy.dot(spatial.reshape(-1), image.reshape(-1))

    def contrast_x_factors(self):
        """Return spatial and temporal factors for gratings varying along x."""
        if self._spatial_factors is None:
            kernel = self.kernel_contrast_component.reshape(
                -1, *self.spatial_shape
            ).sum(axis=1)
            return kernel.T, numpy.eye(kernel.shape[0])

        spatial = numpy.column_stack(
            [
                (
                    component[0].sum() * component[1]
                    if isinstance(component, tuple)
                    else component.sum(axis=0)
                )
                for component in self._spatial_factors
            ]
        )
        spatial -= self.spatial_shape[0] * self._spatial_means
        return spatial, self._temporal_factors

    def __call__(self, image, background_luminance, *, luminance_gain=None):
        """Response to a single rendered image patch."""

        image = numpy.asarray(image)
        if image.shape != self.spatial_shape:
            raise ValueError(
                "image patch shape %s does not match receptive-field shape %s"
                % (image.shape, self.spatial_shape)
            )

        image_sum = image.sum()
        if self._spatial_factors is None:
            contrast = numpy.dot(self.kernel_contrast_component, image.reshape(-1))
        else:
            projections = numpy.array(
                [
                    self._spatial_projection(spatial, image)
                    for spatial in self._spatial_factors
                ]
            )
            contrast = self._temporal_factors @ (
                projections - self._spatial_means * image_sum
            )

        # Normalize contrast by background luminance so it is independent of
        # the overall luminance level.
        # Applying the spatially uniform luminance kernel at every pixel and
        # summing is equivalent to scaling its 1-D course by the image mean.
        return KernelResponse(
            contrast=contrast / background_luminance,
            luminance=self.luminance_impulse(image_sum / image.size, luminance_gain),
        )

    def luminance_impulse(self, luminance, gain=None):
        """Return the signed kernel impulse for a frame's mean luminance."""
        if gain is not None:
            luminance = _saturate_luminance(luminance, *gain)
        return self.kernel_luminance_component * luminance


def _native_current_schedule(times, offset, time_step, continuous):
    times = times + offset
    if continuous and times.size and (
        times.size == 1 or offset + time_step < times[1]
    ):
        # A native cell requires changes strictly after the current time.
        times[0] = offset + time_step
        return times, slice(None)
    return times[1:], slice(1, None)


class CellWithReceptiveField(object):
    r"""
    A model of the input current generated by retinothalamic preprocessing for
    a simulated thalamic relay neuron. It multiplies, in space and time,
    the luminance values impinging on its receptive field by a spatiotemporal
    kernel. Spatial summation over the result of this multiplication at each
    time point gives a current in nA, that may then be injected into a
    simulated thalamic relay neuron.

    initialize() should be called once, before stimulus presentation
    view() should be called in a loop, once for each stimulus frame
    response_current() should be called at the end of stimulus presentation

    Parameters
    ----------

    x , y : float
        x and y coordinates of the center of the RF in visual space.

    receptive_field : SpatioTemporalReceptiveField
        The receptive field object containing the RFs data.

    gain_control : ParameterSet
        The calculated input current values will be multiplied by the gain
        parameter (gain_control.gain), if gain_control.non_linear_gain is None.

        Otherwise, the input current values can be further scaled by a nonlinear
        gain function according to luminance and contrast (parameters set by
        gain_control.non_linear_gain). This nonlinear function mimics the luminance
        and contrast saturation effects of retina interneurons.

    visual_space : VisualSpace
        The object representing the visual space.

    original_2024_lgn_mode : bool
        If True, reproduce the LGN input-current behavior used by the 2024
        LSV1M model version: no filter state is retained between consecutive
        stimuli and the pre-stimulus luminance state is initialized as if the
        filter had previously seen zero luminance. If False, the cell keeps the
        trailing kernel state between presentations and initializes from the
        visual-space background luminance.

    kernel_response_operator : KernelResponseOperator, optional
        Precomputed linear-response operator. Supplying it allows cells that
        share an RF to share its immutable response coefficients as well.

    """

    def __init__(
        self,
        x,
        y,
        receptive_field,
        gain_control,
        visual_space,
        original_2024_lgn_mode=False,
        kernel_response_operator=None,
        frame_luminance_gain=False,
    ):
        self.x = x  # position in space
        self.y = y  #
        self.visual_space = visual_space
        assert isinstance(receptive_field, SpatioTemporalReceptiveField)
        self.receptive_field = receptive_field
        self.gain_control = (
            gain_control  # (nA.m²/cd) could imagine making this a function of
        )
        # the background luminance
        self.i = 0
        self.visual_region = VisualRegion(
            location_x=self.x,
            location_y=self.y,
            size_x=self.receptive_field.width,
            size_y=self.receptive_field.height,
        )
        # logger.debug("view_array.shape = %s" % str(view_array.shape))
        # logger.debug("receptive_field.shape = %s" % str(self.receptive_field.shape))
        # logger.debug("response.shape = %s" % str(self.response.shape))
        if visual_space.update_interval % self.receptive_field.temporal_resolution != 0:
            errmsg = (
                "The receptive field temporal resolution (%g ms) must be an integer multiple of the visual space update interval (%g ms)"
                % (
                    self.receptive_field.temporal_resolution,
                    visual_space.update_interval,
                )
            )
            raise Exception(errmsg)
        self.update_factor = int(
            visual_space.update_interval / self.receptive_field.temporal_resolution
        )
        self.original_2024_lgn_mode = original_2024_lgn_mode
        self.filter_state = None
        self.population_contrast_gain = None
        self.frame_luminance_gain = None
        if frame_luminance_gain:
            nonlinear = gain_control.non_linear_gain
            self.frame_luminance_gain = (
                nonlinear.luminance_gain,
                nonlinear.luminance_scaler,
            )

        self.background_luminance = visual_space.background_luminance
        # The kernel is separated into a luminance and contrast component,
        # which are then scaled separately by the non-linear gain.
        # This separability is based on doi:10.1038/nn1556, although they
        # do the separation there in a different way - multiplicatively, where
        # the partial kernels themselves change with luminance and contrast
        rf = self.receptive_field
        self._validate_receptive_field_shape(rf.shape)
        self.kernel_response_operator = kernel_response_operator
        if self.kernel_response_operator is None:
            self.kernel_response_operator = KernelResponseOperator(
                rf, self._luminance_spatial_scale(rf.shape)
            )
        elif self.kernel_response_operator.receptive_field is not rf:
            raise ValueError("kernel response operator does not match receptive field")
        luminance_kernel = self.kernel_response_operator.kernel_luminance_component
        self.starting_luminance = (
            0 if self.original_2024_lgn_mode else self.background_luminance
        )
        background_drive = self.background_luminance
        starting_drive = self.starting_luminance
        if self.frame_luminance_gain is not None:
            background_drive = _saturate_luminance(
                background_drive, *self.frame_luminance_gain
            )
            starting_drive = _saturate_luminance(
                starting_drive, *self.frame_luminance_gain
            )
        self.null_response = KernelResponse(
            contrast=0,
            luminance=luminance_kernel.sum() * background_drive,
        )

        # Unscaled cumulative sum of the luminance kernel (length = kdur)
        kernel_cumsum = numpy.cumsum(luminance_kernel)
        # Padded, scaled version for background-luminance step response
        self.kernel_luminance_cumsum_padded = numpy.concatenate(
            [[0], background_drive * kernel_cumsum]
        )
        self.luminance_step_response = self.kernel_luminance_cumsum_padded
        self.luminance_steady_state = self.luminance_step_response[-1]

        # Tail from the infinitely long initial field.
        self.starting_luminance_kernel_state = starting_drive * (
            kernel_cumsum[-1] - kernel_cumsum[:-1]
        )

    def _validate_receptive_field_shape(self, kernel_shape):
        assert (
            kernel_shape[0] == kernel_shape[1]
        ), "With the current implementation, receptive fields must be symmetric!"

    def _luminance_spatial_scale(self, kernel_shape):
        """Return the legacy mean-normalized luminance scale."""

        return 1.0

    def initialize(self, stimulus_duration):
        r"""
        Create the array that will contain the current response, and set the
        initial values on the assumption that the system was looking at a blank
        screen of constant luminance prior to stimulus onset.

        Parameters
        ----------

        stimulus_duration : float (ms)
            The duration  of the visual stimulus.

        Notes
        -----

        The response buffer includes extra samples equal to the temporal kernel
        duration. These samples hold the filter tail and are removed when
        converting the kernel response into an injected current.
        """
        rf = self.receptive_field
        self.response_length = int(
            numpy.ceil(stimulus_duration / rf.temporal_resolution) + rf.kernel_duration
        )

        # We assume the model has been looking at starting luminance prior to
        # stimulus onset; thus the initial response is the accumulation of luminance
        # kernel convolution at starting luminance until the present time point
        if self.filter_state is None:
            self.kernel_response = KernelResponse(
                contrast=numpy.zeros(self.response_length),
                luminance=numpy.pad(
                    self.starting_luminance_kernel_state,
                    (
                        0,
                        self.response_length
                        - len(self.starting_luminance_kernel_state),
                    ),
                ),
            )
        else:
            self.kernel_response = KernelResponse(
                contrast=numpy.pad(
                    self.filter_state.contrast,
                    (0, self.response_length - len(self.filter_state.contrast)),
                ),
                luminance=numpy.pad(
                    self.filter_state.luminance,
                    (0, self.response_length - len(self.filter_state.luminance)),
                ),
            )
        assert rf.kernel_duration <= self.response_length
        self.i = 0

    def view(self, frame_mean=None):
        r"""
        Look at the visual space and update t
        Where the kernel temporal resolution is the same as the frame duration
        (visual space update interval):
        R_i = Sum[j=0,L-1] K_j.I_i-j
        where L is the kernel length/duration
        Where the kernel temporal resolution = (frame duration)/α (α an integer)
        R_k = Sum[j=0,L-1] K_j.I_i'
        where i' = (k-j)//α  (// indicates integer division, discarding the
        remainder)
        To avoid loading the entire image sequence into memory, we build up the response array one frame at a time.
        """
        view_array = self.visual_space.view(
            self.visual_region, pixel_size=self.receptive_field.spatial_resolution
        )
        normalization = (
            self.background_luminance
            if frame_mean is None
            else (frame_mean if frame_mean > 0 else 1.0)
        )
        linear_response = self.kernel_response_operator(
            view_array, normalization, luminance_gain=self.frame_luminance_gain
        )
        contrast_time_course = linear_response.contrast
        if self.population_contrast_gain is not None:
            contrast_time_course = self.population_contrast_gain.scale_impulse(
                contrast_time_course, view_array, frame_mean
            )
        luminance_time_course = linear_response.luminance
        self.va = view_array

        d = self.receptive_field.kernel_duration
        if self.update_factor != 1.0:
            for j in range(self.i, self.i + self.update_factor):
                self.kernel_response.contrast[j : j + d] += contrast_time_course[:d]
                self.kernel_response.luminance[j : j + d] += luminance_time_course[:d]
        else:
            self.kernel_response.contrast[self.i : self.i + d] += contrast_time_course[
                :d
            ]
            self.kernel_response.luminance[
                self.i : self.i + d
            ] += luminance_time_course[:d]

        self.i += (
            self.update_factor
        )  # we assume there is only ever 1 visual space used between initializations

    def gain_function(self, response, gain, scaler):
        r"""
        Scale the response by a symmetric Naka-Rushton function to
        achieve the variable luminance/contrast gain observed in the retina.
        """
        return gain * response / (numpy.abs(response) + scaler)

    def luminance_current(self, response):
        """Convert the accumulated luminance response to current."""
        if self.frame_luminance_gain is not None:
            return response
        nonlinear = self.gain_control.non_linear_gain
        return self.gain_function(
            response, nonlinear.luminance_gain, nonlinear.luminance_scaler
        )

    def response_current(self, kernel_response):
        r"""
        Sum the contrast and luminance currents after applying any remaining
        gain. Returns a dictionary containing 'times' and 'amplitudes'.

        Parameters
        ----------
        kernel_response : KernelResponse
            Contrast and luminance components of the convolution response for
            one stimulus presentation.

        Returns
        -------
        dict
            Dictionary with ``times`` in ms and ``amplitudes`` in nA. The final
            kernel-duration tail is omitted from the returned arrays. In normal
            mode, that omitted tail is retained internally and used as the
            initial filter state for the next presentation.
        """
        kdur = self.receptive_field.kernel_duration
        # We scale the luminance and contrast components separately,
        # and then add them
        nlg = self.gain_control.non_linear_gain
        if self.population_contrast_gain is not None:
            contrast_response = kernel_response.contrast
        else:
            contrast_response = self.gain_function(
                kernel_response.contrast, nlg.contrast_gain, nlg.contrast_scaler
            )
        luminance_response = self.luminance_current(kernel_response.luminance)
        response = contrast_response + luminance_response

        # Remove extra padding at the end
        response = response[:-kdur]
        time_points = self.receptive_field.temporal_resolution * numpy.arange(
            0, len(response)
        )

        if not self.original_2024_lgn_mode:
            self.filter_state = KernelResponse(
                contrast=kernel_response.contrast[-kdur:].copy(),
                luminance=kernel_response.luminance[-kdur:].copy(),
            )
        return {"times": time_points, "amplitudes": response}


class EccentricityDependentCellWithReceptiveField(CellWithReceptiveField):
    """Per-cell eccentricity RF path, including rectangular scaled support."""

    def __init__(
        self,
        x,
        y,
        receptive_field,
        gain_control,
        visual_space,
        original_2024_lgn_mode=False,
        kernel_response_operator=None,
        debug_legacy_luminance_normalization=False,
        frame_luminance_gain=False,
    ):
        # TEMPORARY DEBUG COMPATIBILITY ONLY. This deliberately restores the
        # legacy bug that used the spatial mean after the RF had already been
        # sample-normalized, losing a factor nx * ny. Do not make this a
        # production model choice or use it for accepted calibrations.
        self.debug_legacy_luminance_normalization = bool(
            debug_legacy_luminance_normalization
        )
        super().__init__(
            x,
            y,
            receptive_field,
            gain_control,
            visual_space,
            original_2024_lgn_mode,
            kernel_response_operator,
            frame_luminance_gain=frame_luminance_gain,
        )

    def _validate_receptive_field_shape(self, kernel_shape):
        pass

    def _luminance_spatial_scale(self, kernel_shape):
        """Scale the spatial mean into the full spatial sum."""

        if self.debug_legacy_luminance_normalization:
            return 1.0
        return kernel_shape[0] * kernel_shape[1]


class SpatioTemporalFilterRetinaLGN(SensoryInputComponent):
    r"""
    Retinothalamic preprocessing with spatiotemporal receptive fields feeding
    simulated thalamic relay neurons.

    Parameters
    ----------

    density : int (1/degree^2)
        Number of neurons to simulate per square degree of visual space.

    size : tuple (degree,degree)
        The x and y size of the visual field.

    linear_scaler : float
        The linear scaler that the RF output is multiplied with.

    mpi_reproducible_noise : bool
        If true the background noise is generated in such a way that is
        reproducible across runs using different numbers of MPI processes.
        Significant slowdown if True.

    recorders : ParameterSet
        Recorder configuration passed to the simulated thalamic relay sheets.

    recording_interval : float
        Sampling interval for recorded variables on the simulated thalamic
        relay sheets.

    receptive_field : ParameterSet
        Parameters describing the receptive-field function, its spatial and
        temporal extent, and the quantization resolution.

    original_2024_lgn_mode : bool
        If True, use the legacy LGN behavior needed to reproduce the 2024 LSV1M
        reference data. This disables filter-state carry-over, starts filters
        from zero luminance, and uses the historical optimized null-stimulus
        current injection path. If False, filter state is retained across
        consecutive presentations and null input is computed through the same
        kernel-response machinery as explicit stimuli.

    cell : ParameterSet
        PyNN cell configuration for the simulated thalamic relay cell
        populations.

    gain_control : ParameterSet
        Gain and nonlinear gain parameters used to transform receptive-field
        responses into injected currents.

    noise : ParameterSet
        Mean and standard deviation of the additive current noise.

    Notes
    -----

    Stimulus responses are cached only in memory for the lifetime of the
    component. The cache is keyed by the stimulus identity with ``trial`` ignored,
    so repeated trials can reuse the same receptive-field convolution while
    still receiving independently generated noise.

    """

    required_parameters = ParameterSet(
        {
            "density": int,  # neurons per degree squared
            "size": tuple,  # degrees of visual field
            "linear_scaler": float,  # linear scaler that the RF output is multiplied with
            "mpi_reproducible_noise": bool,  # if True, noise is precomputed and StepCurrentSource is used which makes it slower
            "recorders": ParameterSet,
            "recording_interval": float,
            "receptive_field": ParameterSet(
                {
                    "func": str,
                    "func_params": ParameterSet,
                    "width": float,
                    "height": float,
                    "spatial_resolution": float,
                    "temporal_resolution": float,
                    "duration": float,
                }
            ),
            "original_2024_lgn_mode": bool,
            "cell": ParameterSet(
                {
                    "model": str,
                    "params": ParameterSet,
                    "receptors": ParameterSet,
                    "native_nest": bool,
                    "initial_values": ParameterSet,
                }
            ),
            "gain_control": {
                "gain": float,
                "non_linear_gain": ParameterSet(
                    {
                        "luminance_gain": float,
                        "luminance_scaler": float,
                        "contrast_gain": float,
                        "contrast_scaler": float,
                    }
                ),
            },
            "noise": ParameterSet(
                {
                    "mean": float,
                    "stdev": float,  # nA
                }
            ),
        }
    )

    def __init__(self, model, parameters):
        SensoryInputComponent.__init__(self, model, parameters)
        self.shape = (self.parameters.density, self.parameters.density)
        self.sheets = OrderedDict()
        self.rf_types = ("X_ON", "X_OFF")
        sim = self.model.sim
        self.pops = OrderedDict()

        if self.parameters.cell.model[-6:] == "_sc_nc":
            self.integrated_cs = True
            import copy

            cell = copy.deepcopy(self.parameters.cell)
            cell.params.update(
                [
                    ("mean", self.parameters.noise.mean * 1000),
                    ("std", self.parameters.noise.stdev * 1000),
                    ("dt", self.model.sim.get_time_step()),
                ]
            )
        else:
            self.integrated_cs = False
            self.scs = OrderedDict()
            self.ncs = OrderedDict()
            cell = self.parameters.cell

        self.ncs_rng = OrderedDict()
        self.internal_stimulus_cache = OrderedDict()
        for rf_type in self.rf_types:

            p = RetinalUniformSheet(
                model,
                ParameterSet(
                    {
                        "sx": self.parameters.size[0],
                        "sy": self.parameters.size[1],
                        "density": self.parameters.density,
                        "cell": cell,
                        "name": rf_type,
                        "artificial_stimulators": OrderedDict(),
                        "recorders": self.parameters.recorders,
                        "recording_interval": self.parameters.recording_interval,
                        "mpi_safe": False,
                    }
                ),
            )
            self.sheets[rf_type] = p

        for rf_type in self.rf_types:
            self.ncs_rng[rf_type] = []
            seeds = mozaik.get_seeds((self.sheets[rf_type].pop.size,))

            if self.integrated_cs:
                for i, lgn_cell in enumerate(self.sheets[rf_type].pop.all_cells):
                    if self.sheets[rf_type].pop._mask_local[i]:
                        self.ncs_rng[rf_type].append(
                            numpy.random.RandomState(seed=seeds[i])
                        )
            else:
                self.scs[rf_type] = []
                self.ncs[rf_type] = []
                for i, lgn_cell in enumerate(self.sheets[rf_type].pop.all_cells):
                    scs = sim.StepCurrentSource(times=[0.0], amplitudes=[0.0])

                    if not self.parameters.mpi_reproducible_noise:
                        ncs = sim.NoisyCurrentSource(**self.parameters.noise)
                    else:
                        ncs = sim.StepCurrentSource(times=[0.0], amplitudes=[0.0])

                    if self.sheets[rf_type].pop._mask_local[i]:
                        self.ncs_rng[rf_type].append(
                            numpy.random.RandomState(seed=seeds[i])
                        )
                        self.scs[rf_type].append(scs)
                        self.ncs[rf_type].append(ncs)
                    lgn_cell.inject(scs)
                    lgn_cell.inject(ncs)

        P_rf = self.parameters.receptive_field
        rf_function = eval(P_rf.func)

        rf_ON = SpatioTemporalReceptiveField(
            rf_function, P_rf.func_params, P_rf.width, P_rf.height, P_rf.duration
        )
        rf_OFF = SpatioTemporalReceptiveField(
            rf_function,
            P_rf.func_params,
            P_rf.width,
            P_rf.height,
            P_rf.duration,
            polarity=-1.0,
        )

        dx = dy = P_rf.spatial_resolution
        dt = P_rf.temporal_resolution
        for rf in rf_ON, rf_OFF:
            rf.quantize(dx, dy, dt, use_factorization=True)

        self.rf = {"X_ON": rf_ON, "X_OFF": rf_OFF}
        self.kernel_response_operators = {
            rf_type: KernelResponseOperator(rf) for rf_type, rf in self.rf.items()
        }

        # create population of CellWithReceptiveFields, setting the receptive
        # field centres based on the size/location of self
        logger.debug("Creating population of `CellWithReceptiveField`s")
        self.input_cells = OrderedDict()
        for rf_type in self.rf_types:
            self.input_cells[rf_type] = []
            for i in numpy.nonzero(self.sheets[rf_type].pop._mask_local)[0]:
                cell = CellWithReceptiveField(
                    self.sheets[rf_type].pop.positions[0][i],
                    self.sheets[rf_type].pop.positions[1][i],
                    self.rf[rf_type],
                    self.parameters.gain_control,
                    model.input_space,
                    self.parameters.original_2024_lgn_mode,
                    self.kernel_response_operators[rf_type],
                )
                self.input_cells[rf_type].append(cell)

    @property
    def visual_space_resolution_deg(self):
        """Return the configured legacy visual-space pixel size in degrees."""

        return self.parameters.receptive_field.spatial_resolution

    def _noise_parameters(self, rf_type):
        """Return the noise parameters used by one response polarity."""

        return self.parameters.noise

    def process_input(self, visual_space, stimulus, duration=None, offset=0):
        r"""
        Present a visual stimulus to the model and create currents for the
        simulated thalamic relay neurons.

        Parameters
        ----------

        visual_space : VisualSpace
            The visual space to which the stimuli are presented.

        stimulus : VisualStimulus
            The visual stimulus to be shown.

        duration : int (ms)
            The time for which we will simulate the stimulus

        offset : int(ms)
            The time (in absolute time of the whole simulation) at which the stimulus starts.


        Returns
        -------

        retinal_input : list(ndarray)
            List of 2D arrays containing the frames of luminances that were presented to the retina.


        """
        logger.debug("Presenting visual stimulus from visual space %s" % visual_space)
        visual_space.set_duration(duration)
        self.input = visual_space
        population_contrast = self.parameters.get("population_contrast") is not None
        if population_contrast or self.parameters.get("frame_luminance_gain", False):
            # The RF tail can depend on the preceding presentation.
            responses, retinal_input = self.calculate_kernel_responses(
                visual_space, duration
            )
            self.inject_currents(
                self._calculate_input_currents(responses), duration, offset
            )
            return retinal_input
        st = MozaikParametrized.idd(stimulus)
        st.trial = None  # to avoid recalculating RFs response to multiple trials of the same stimulus

        # We check if we haven't already presented it during this simulation run.
        # This is mainly to avoid regenerating stimuli for multiple trials.
        if str(st) in self.internal_stimulus_cache:
            kernel_responses, retinal_input = self.internal_stimulus_cache[str(st)]
        else:
            kernel_responses, retinal_input = self.calculate_kernel_responses(
                visual_space, duration
            )
        input_currents = self._calculate_input_currents(kernel_responses)
        self.inject_currents(input_currents, duration, offset)

        # also save into internal cache
        self.internal_stimulus_cache[str(st)] = (
            copy.deepcopy(kernel_responses),
            retinal_input,
        )

        return retinal_input

    def inject_currents(self, input_currents, duration=None, offset=0):
        r"""
        Inject precomputed current traces into the simulated thalamic relay
        neurons.

        Parameters
        ----------
        input_currents : OrderedDict
            Mapping from RF type (``X_ON`` or ``X_OFF``) to a list of current
            dictionaries, one per local simulated thalamic relay neuron. Each
            dictionary contains ``times`` in ms and ``amplitudes`` in nA.

        duration : float (ms)
            Duration of the current injection. Used to generate reproducible
            noise traces when ``mpi_reproducible_noise`` is enabled.

        offset : float (ms)
            Absolute simulator time at which the stimulus starts.

        Notes
        -----
        The integrated current-source cell model expects amplitudes in pA, so
        amplitudes are scaled by 1000 on that path. In legacy 2024 mode, the
        historical PyNN/NEST offset correction is preserved only for the
        integrated current-source path; ordinary StepCurrentSource injection
        keeps the old uncorrected timing.
        """
        ts = self.model.sim.get_time_step()
        if self.parameters.original_2024_lgn_mode and self.integrated_cs:
            offset = convert_time_pyNN_to_nest(self.model.sim, offset) + ts

        for rf_type in self.rf_types:
            assert isinstance(input_currents[rf_type], list)
            if self.integrated_cs:
                continuous_rf_history = (
                    self.parameters.get("population_contrast") is not None
                    or self.parameters.get("frame_luminance_gain", False)
                )
                for i, (lgn_cell, input_current) in enumerate(
                    zip(self.sheets[rf_type].pop, input_currents[rf_type])
                ):
                    assert isinstance(input_current, dict)
                    t, samples = _native_current_schedule(
                        input_current["times"], offset, ts, continuous_rf_history
                    )
                    a = self.parameters.linear_scaler * input_current["amplitudes"]
                    lgn_cell.set_parameters(
                        amplitude_times=t, amplitude_values=a[samples] * 1000
                    )

            else:
                with self.model.sim.state.freeze_time():
                    for i, (lgn_cell, input_current, scs, ncs) in enumerate(
                        zip(
                            self.sheets[rf_type].pop,
                            input_currents[rf_type],
                            self.scs[rf_type],
                            self.ncs[rf_type],
                        )
                    ):
                        assert isinstance(input_current, dict)
                        t = input_current["times"] + offset
                        a = self.parameters.linear_scaler * input_current["amplitudes"]
                        scs.set_parameters(times=t, amplitudes=a, copy=False)
                        if self.parameters.mpi_reproducible_noise:
                            t = numpy.arange(0, duration, ts) + offset
                            noise = self._noise_parameters(rf_type)
                            amplitudes = noise.mean + noise.stdev * self.ncs_rng[
                                rf_type
                            ][i].randn(len(t))
                            ncs.set_parameters(
                                times=t, amplitudes=amplitudes, copy=False
                            )

    def _provide_legacy_null_input(self, visual_space, duration=None, offset=0):
        r"""
        Inject the optimized null-stimulus current used by legacy 2024 runs.

        This is intentionally separate from ``calculate_null_input`` and
        ``inject_currents`` because the old implementation did not construct a
        full time series. It injected one constant two-point current step per RF
        type and used a historical StepCurrentSource timing workaround
        (``offset + 3 * timestep``) on the non-integrated current-source path.
        """
        ts = self.model.sim.get_time_step()
        if self.integrated_cs:
            new_offset = convert_time_pyNN_to_nest(self.model.sim, offset) + ts
            times = numpy.array(
                [new_offset, duration - visual_space.update_interval + new_offset]
            )
        else:
            times = numpy.array(
                [offset + 3 * ts, duration - visual_space.update_interval + offset]
            )

        for rf_type in self.rf_types:
            cell = self.input_cells[rf_type][0]
            nlg = cell.gain_control.non_linear_gain
            amplitude = cell.null_response.luminance
            amplitude = self.parameters.linear_scaler * cell.gain_function(
                amplitude, nlg.luminance_gain, nlg.luminance_scaler
            )

            if self.integrated_cs:
                for lgn_cell in self.sheets[rf_type].pop:
                    lgn_cell.set_parameters(
                        amplitude_times=times,
                        amplitude_values=numpy.zeros_like(times) + amplitude * 1000,
                    )
            else:
                with self.model.sim.state.freeze_time():
                    for i, (scs, ncs) in enumerate(
                        zip(self.scs[rf_type], self.ncs[rf_type])
                    ):
                        scs.set_parameters(
                            times=times,
                            amplitudes=numpy.zeros_like(times) + amplitude,
                            copy=False,
                        )
                        if self.parameters.mpi_reproducible_noise:
                            t = numpy.arange(0, duration, ts) + offset
                            noise = self._noise_parameters(rf_type)
                            amplitudes = noise.mean + noise.stdev * self.ncs_rng[
                                rf_type
                            ][i].randn(len(t))
                            ncs.set_parameters(
                                times=t, amplitudes=amplitudes, copy=False
                            )

    def calculate_null_input(self, duration=None):
        r"""
        Calculate current traces for a blank screen, retaining the convolution
        tail.

        Parameters
        ----------
        duration : float (ms)
            Duration of the blank presentation.

        Returns
        -------
        OrderedDict
            Mapping from RF type to a list of current dictionaries, one per
            local simulated thalamic relay neuron. Each dictionary contains
            ``times`` in ms and ``amplitudes`` in nA.

        Notes
        -----
        This method is used only when ``original_2024_lgn_mode`` is False.
        Legacy-mode null input is handled by ``_provide_legacy_null_input`` so
        that the old shortcut remains isolated and easy to remove.
        """
        input_currents = OrderedDict()
        for rf_type in self.rf_types:
            input_currents[rf_type] = []
            for cell in self.input_cells[rf_type]:
                # TODO: reject null durations that are not an integer multiple
                # of the visual-space update interval. ceil() lengthens such a
                # segment (e.g. 150 ms -> 43 x 3.5 ms = 150.5 ms), so
                # consecutive segments overlap by a fraction of a sample and
                # the carried kernel tail (and any stateful current filter)
                # is no longer exactly continuous.
                num_frames = (
                    int(numpy.ceil(duration / cell.visual_space.update_interval))
                    * cell.update_factor
                )
                cell.initialize(duration)

                kdur = cell.receptive_field.kernel_duration
                # Build background luminance step response extended to the
                # needed length (num_frames + kdur)
                step_on = numpy.concatenate(
                    [
                        cell.luminance_step_response[1:],  # t = 1..kdur
                        numpy.full(
                            num_frames, cell.luminance_steady_state
                        ),  # t = kdur+1 .. kdur+num_frames
                    ]
                )
                # Delayed step (subtract after num_frames)
                step_off = numpy.concatenate(
                    [
                        numpy.zeros(num_frames),  # delay
                        cell.luminance_step_response[
                            1:kdur
                        ],  # same shape as step_on's tail
                    ]
                )
                added_luminance = (
                    step_on[: num_frames + kdur - 1] - step_off[: num_frames + kdur - 1]
                )

                # Pad to full kernel_response length (last sample stays zero)
                if len(added_luminance) < len(cell.kernel_response.luminance):
                    added_luminance = numpy.pad(
                        added_luminance,
                        (0, len(cell.kernel_response.luminance) - len(added_luminance)),
                    )
                cell.kernel_response.luminance += added_luminance
                input_currents[rf_type].append(
                    cell.response_current(cell.kernel_response)
                )

        return input_currents

    def provide_null_input(self, visual_space, duration=None, offset=0):
        r"""
        This function exists for optimization purposes. It is the analog to
        :func:`process_input` for the special case when a blank stimulus is
        shown.

        Parameters
        ----------

        visual_space : VisualSpace
            The visual space to which the blank stimulus are presented.

        duration : int (ms)
            The time for which we will simulate the blank stimulus

        offset : int(ms)
            The time (in absolute time of the whole simulation) at which the stimulus starts.

        Returns
        -------

        None
            The generated currents are injected into the simulated thalamic
            relay neurons directly.

        Notes
        -----
        In normal mode, blank input is represented as a finite background
        luminance step and goes through the same current-injection machinery as
        explicit stimuli. In ``original_2024_lgn_mode``, this dispatches to the
        historical optimized null path to reproduce the 2024 reference data.
        Once ``original_2024_lgn_mode`` is no longer needed, it can be merged
        with ``calculate_null_input``.
        """
        if self.parameters.original_2024_lgn_mode:
            self._provide_legacy_null_input(visual_space, duration, offset)
        else:
            self.inject_currents(self.calculate_null_input(duration), duration, offset)

    def calculate_kernel_responses(self, visual_space, duration):
        r"""
        Convolve all local receptive-field cells with the current visual input.

        Parameters
        ----------
        visual_space : VisualSpace
            Visual space containing the stimulus objects to sample.

        duration : float (ms)
            Duration over which frames should be sampled. If None, the maximum
            duration of objects in ``visual_space`` is used.

        Returns
        -------
        tuple
            ``(kernel_responses, retinal_input)`` where ``kernel_responses`` is
            an ``OrderedDict`` mapping RF type to a list of ``KernelResponse``
            objects, one per local simulated thalamic relay neuron.
            ``retinal_input`` contains stored stimulus frames when
            ``store_stimuli`` is enabled; otherwise it contains ``None``
            entries matching the frame updates.
        """
        assert isinstance(visual_space, VisualSpace)
        if duration is None:
            duration = visual_space.get_maximum_duration()

        logger.debug("Processing frames")

        t = 0
        retinal_input = []

        for rf_type in self.rf_types:
            for cell in self.input_cells[rf_type]:
                cell.initialize(duration)

        population_contrast = self.parameters.get("population_contrast") is not None
        initial_time = (
            visual_space.frame_number * visual_space.update_interval
            if population_contrast or self.parameters.get("frame_luminance_gain", False)
            else 0.0
        )
        while t < duration:
            t = visual_space.update() - initial_time
            if population_contrast:
                frame = visual_space.view(
                    self.model.visual_field, pixel_size=self.visual_space_resolution_deg
                )
                frame_mean = float(frame.mean())
                for cells in self.input_cells.values():
                    for cell in cells:
                        cell.view(frame_mean)
            else:
                for cells in self.input_cells.values():
                    for cell in cells:
                        cell.view()
                frame = None
                if self.model.parameters.store_stimuli:
                    visual_region = VisualRegion(
                        location_x=0,
                        location_y=0,
                        size_x=self.model.visual_field.size_x,
                        size_y=self.model.visual_field.size_y,
                    )
                    frame = visual_space.view(
                        visual_region, pixel_size=self.visual_space_resolution_deg
                    )
            retinal_input.append(frame if self.model.parameters.store_stimuli else None)

        kernel_responses = OrderedDict()
        for rf_type in self.rf_types:
            kernel_responses[rf_type] = [
                cell.kernel_response for cell in self.input_cells[rf_type]
            ]
        return (kernel_responses, retinal_input)

    def _calculate_input_currents(self, kernel_responses=None):
        r"""
        Calculate the input currents for all cells.

        Parameters
        ----------
        kernel_responses : OrderedDict
            Mapping from RF type to the ``KernelResponse`` objects produced by
            ``calculate_kernel_responses``.

        Returns
        -------
        OrderedDict
            Mapping from RF type to current dictionaries suitable for
            ``inject_currents``.
        """
        input_currents = OrderedDict()
        for rf_type in kernel_responses.keys():
            input_currents[rf_type] = [
                cell.response_current(kernel_response)
                for cell, kernel_response in zip(
                    self.input_cells[rf_type], kernel_responses[rf_type]
                )
            ]
        return input_currents


class EccentricityDependentSpatioTemporalFilterRetinaLGN(SensoryInputComponent):
    """Per-cell LGN RFs with eccentric or uniform spatial populations.

    Global ON/OFF positions are sampled independently, while each locally
    owned relay cell receives a complete Cai97 kernel whose spatial scale is
    derived from its eccentricity and whose temporal scale is sampled from a
    truncated log-normal distribution. ``spatial_layout`` selects a uniform
    rectangle when supplied as ``{size: (width, height), density: cells/deg²}``.
    In that mode RF spatial sizes come directly from ``receptive_field``.
    ``temporal_scale_mode`` selects ``uniform``, ``lognormal`` or ``custom``; in each
    case ``temporal_scale`` multiplies the dilation (larger means slower).
    """

    required_parameters = ParameterSet(
        {
            "spatial_layout": ParameterSet,
            "temporal_scale_mode": str,
            "temporal_scale": float,
            "number_per_polarity": int,
            "minimum_eccentricity_deg": float,
            "maximum_eccentricity_deg": (float, type(None)),
            "minimum_samples_per_center_sigma": float,
            "visual_space_pixel_size_deg": (float, type(None)),
            "topography": ParameterSet(
                {
                    "cap_eccentricity": (float, type(None)),
                    "full_max_eccentricity": float,
                    "beta": float,
                }
            ),
            "temporal_scale_distribution": ParameterSet(
                {
                    "mu": float,
                    "sigma": float,
                    "lower_quantile": float,
                    "upper_quantile": float,
                }
            ),
            "center_size_log10_residual_sd": float,
            "center_size_truncation_sd": float,
            # TEMPORARY DEBUG ONLY: restore the known-buggy legacy luminance
            # spatial-mean response. This must remain False in production.
            "debug_legacy_luminance_normalization": bool,
            # Interpret supplied luminance scalers in spatial-mean units and
            # convert them per cell for the normal spatial-sum response.
            "luminance_scaler_spatial_mean_units": bool,
            # Use sample-count RF normalization and convert both gain scalers
            # from historical absolute-sum/grid-volume normalization units.
            "rf_scaler_historical_normalization_units": bool,
            # Optional RF construction profile; selection still uses receptive_field.
            "receptive_field_parameterization": ParameterSet,
            # TEMPORARY DEBUG ONLY: substitute the historical Cai97 RF family
            # and exact historical absolute-sum normalization while preserving
            # the selected cells' preferred frequencies.
            "debug_historical_cai97_receptive_field": bool,
            "linear_scaler": float,
            "mpi_reproducible_noise": bool,
            "recorders": ParameterSet,
            "recording_interval": float,
            "receptive_field": ParameterSet(
                {
                    "func": str,
                    "func_params": ParameterSet,
                    "width": float,
                    "height": float,
                    "temporal_resolution": float,
                    "duration": float,
                }
            ),
            "original_2024_lgn_mode": bool,
            # Select A or B to use the calibrated 50 ms spiking contrast model.
            "population_contrast": (str, type(None)),
            # Evaluate luminance gain on the rendered RF patch each frame.
            # In this mode the luminance scalers are in stimulus luminance units.
            "frame_luminance_gain": bool,
            "cell": ParameterSet(
                {
                    "model": str,
                    "params": ParameterSet,
                    "receptors": ParameterSet,
                    "native_nest": bool,
                    "initial_values": ParameterSet,
                }
            ),
            "gain_control": {
                "gain": float,
                "non_linear_gain": ParameterSet(
                    {
                        "luminance_gain_ON": float,
                        "luminance_scaler_ON": float,
                        "luminance_gain_OFF": float,
                        "luminance_scaler_OFF": float,
                        "contrast_gain": float,
                        "contrast_scaler": float,
                    }
                ),
            },
            "noise": ParameterSet(
                {
                    "X_ON": ParameterSet(
                        {
                            "mean": float,
                            "stdev": float,
                        }
                    ),
                    "X_OFF": ParameterSet(
                        {
                            "mean": float,
                            "stdev": float,
                        }
                    ),
                }
            ),
            # Optional causal AdExp temporal-compensation filter applied to the
            # RF-derived current of each polarity before injection (None
            # disables it). Coefficients are identified offline by
            # devtools/lgn_eccentricity_validation/fit_temporal_compensation.py.
            "temporal_compensation": ParameterSet(
                {
                    "sample_interval_ms": float,
                    "X_ON": ParameterSet({"b": list, "a": list}),
                    "X_OFF": ParameterSet({"b": list, "a": list}),
                    "provenance": ParameterSet,
                }
            ),
        }
    )

    def check_parameters(self, parameters):
        # Preserve existing eccentricity profiles without adding required input
        # fields to every saved parameter pack, including direct schema checks.
        parameters.setdefault("spatial_layout", None)
        parameters.setdefault("temporal_scale_mode", "lognormal")
        parameters.setdefault("temporal_scale", 1.0)
        version = parameters.setdefault("population_contrast", None)
        parameters.setdefault("frame_luminance_gain", False)
        if version is not None:
            if version not in ("A", "B"):
                raise ValueError("LGN contrast population version must be A or B")
            if parameters.get("temporal_compensation") is None:
                from mozaik.models.vision.lgn_contrast import load_current_calibration

                parameters["temporal_compensation"] = ParameterSet(
                    load_current_calibration(
                        parameters.cell.model, parameters.cell.params.as_dict()
                    )["temporal_compensation"]
                )
        # Command-line overrides can supply nested parameter sets as dictionaries.
        for name in (
            "receptive_field_parameterization",
            "temporal_compensation",
            "spatial_layout",
        ):
            settings = parameters.get(name)
            if isinstance(settings, dict) and not isinstance(settings, ParameterSet):
                parameters[name] = ParameterSet(settings)
        if (
            parameters.spatial_layout is not None
            and "number_per_polarity" not in parameters
        ):
            layout = parameters.spatial_layout
            parameters["number_per_polarity"] = int(
                layout.size[0] * layout.size[1] * layout.density
            )
        super().check_parameters(parameters)

    def __init__(self, model, parameters):
        SensoryInputComponent.__init__(self, model, parameters)
        if self.parameters.debug_legacy_luminance_normalization:
            logger.warning(_DEBUG_LEGACY_LUMINANCE_NORMALIZATION_WARNING)
        if self.parameters.debug_historical_cai97_receptive_field:
            logger.warning(_DEBUG_HISTORICAL_CAI97_RF_WARNING)
        self._validate_stage_2_parameters()
        self._validate_receptive_field_parameters()
        if not hasattr(model, "visual_field"):
            raise ValueError(
                "model.visual_field must exist before constructing eccentricity "
                "LGN input; eccentricity mode currently requires a "
                "fixation-centred visual rectangle"
            )

        self.topography = (
            RadiallySymmetricLGNTopography(
                model.visual_field,
                self.parameters.topography,
                self.parameters.maximum_eccentricity_deg,
            )
            if self.parameters.spatial_layout is None
            else None
        )
        self._validate_eccentricity_domain()
        self.rf_types = ("X_ON", "X_OFF")
        self.sheets = OrderedDict()
        self.pops = OrderedDict()
        self.ncs_rng = OrderedDict()
        self.internal_stimulus_cache = OrderedDict()

        if self.parameters.cell.model[-6:] == "_sc_nc":
            self.integrated_cs = True
        else:
            self.integrated_cs = False
            self.scs = OrderedDict()
            self.ncs = OrderedDict()

        try:
            pynn_seed = self.model.parameters.pynn_seed
        except AttributeError as exc:
            raise ValueError(
                "model.parameters.pynn_seed is required for population-plan sampling"
            ) from exc
        legacy_placement = getattr(self, "legacy_uniform_placement", False)
        if legacy_placement:
            # Preserve legacy RNG order: both populations/positions precede
            # noise seeding. This keeps cortical placement and wiring matched.
            for rf_type in self.rf_types:
                self.sheets[rf_type] = self._create_retinal_sheet(rf_type)
        if self.parameters.spatial_layout is None:
            sampled_population_plan = sample_eccentricity_lgn_population_plan(
                self.topography,
                self._population_plan_sample_count(),
                self.parameters.minimum_eccentricity_deg,
                mozaik.get_seeds(2),
                pynn_seed,
                self.parameters.temporal_scale_distribution,
                self.parameters.center_size_log10_residual_sd,
                self.parameters.center_size_truncation_sd,
                self.parameters.temporal_scale_mode,
                self.parameters.temporal_scale,
            )
        else:
            layout = self.parameters.spatial_layout
            sampled_population_plan = sample_uniform_lgn_population_plan(
                layout.size,
                layout.density,
                self.parameters.receptive_field.func_params.sigma_c,
                None if legacy_placement else mozaik.get_seeds(2),
                pynn_seed,
                self.parameters.temporal_scale_distribution,
                self.parameters.temporal_scale_mode,
                self.parameters.temporal_scale,
                positions_by_type=(
                    {
                        rf_type: self.sheets[rf_type].canonical_positions_deg
                        for rf_type in self.rf_types
                    }
                    if legacy_placement
                    else None
                ),
            )
        self._population_plan_source_sizes = OrderedDict(
            (
                rf_type,
                int(sampled_population_plan[rf_type]["positions_deg"].shape[1]),
            )
            for rf_type in self.rf_types
        )
        self.population_plan = self._select_population_plan_for_construction(
            sampled_population_plan
        )
        self._validate_population_plan()

        if not legacy_placement:
            for rf_type in self.rf_types:
                self.sheets[rf_type] = self._create_retinal_sheet(
                    rf_type, self.population_plan[rf_type]["positions_deg"]
                )

        self._initialize_noise_sources()
        self._initialize_receptive_fields()
        self._initialize_temporal_compensation()
        if self.parameters.population_contrast is not None:
            self._initialize_population_contrast()

    def _create_retinal_sheet(self, rf_type, positions=None):
        cell = copy.deepcopy(self.parameters.cell)
        if self.integrated_cs:
            noise = self._noise_parameters(rf_type)
            cell.params.update(
                [
                    ("mean", noise.mean * 1000),
                    ("std", noise.stdev * 1000),
                    ("dt", self.model.sim.get_time_step()),
                ]
            )
        sheet_parameters = {
            "cell": cell,
            "name": rf_type,
            "artificial_stimulators": OrderedDict(),
            "recorders": self.parameters.recorders,
            "recording_interval": self.parameters.recording_interval,
            "mpi_safe": False,
        }
        if self.parameters.spatial_layout is None:
            return RetinalInhomogeneousDiskSheet(
                self.model, ParameterSet(sheet_parameters), positions, self.topography
            )
        layout = self.parameters.spatial_layout
        sheet_parameters.update(
            sx=layout.size[0], sy=layout.size[1], density=layout.density
        )
        return RetinalUniformSheet(
            self.model, ParameterSet(sheet_parameters), positions_deg=positions
        )

    def _population_plan_sample_count(self):
        """Return production count; validation overrides to sample extra candidates."""

        return self.parameters.number_per_polarity

    def _select_population_plan_for_construction(self, sampled_population_plan):
        """Return all rows; validation overrides to select a construction subset."""

        return sampled_population_plan

    def _validate_population_plan(self):
        expected_number = self.parameters.number_per_polarity
        for rf_type in self.rf_types:
            values = self.population_plan[rf_type]
            positions = values["positions_deg"]
            expected_shapes = {
                "positions_deg": (2, expected_number),
                "eccentricities_deg": (expected_number,),
                "center_sigmas_deg": (expected_number,),
                "temporal_scales": (expected_number,),
                "source_indices": (expected_number,),
            }
            for name, shape in expected_shapes.items():
                if values[name].shape != shape:
                    raise ValueError(
                        f"population plan {rf_type}.{name} has shape "
                        f"{values[name].shape}, expected {shape}"
                    )
            if not all(numpy.all(numpy.isfinite(values[name])) for name in values):
                raise ValueError(
                    f"population plan {rf_type} contains non-finite values"
                )
            source_indices = values["source_indices"]
            source_size = self._population_plan_source_sizes[rf_type]
            if numpy.any(source_indices < 0) or numpy.any(
                source_indices >= source_size
            ):
                raise ValueError(
                    f"population plan {rf_type}.source_indices are outside the "
                    "sampled population"
                )
            expected_eccentricities = numpy.hypot(positions[0], positions[1])
            if not numpy.allclose(
                values["eccentricities_deg"],
                expected_eccentricities,
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError(
                    f"population plan {rf_type} eccentricities do not match positions"
                )

    def _validate_stage_2_parameters(self):
        number = self.parameters.number_per_polarity
        if (
            isinstance(number, bool)
            or not isinstance(number, numbers.Integral)
            or number <= 0
        ):
            raise ValueError("number_per_polarity must be an integer greater than zero")
        if self.parameters.original_2024_lgn_mode:
            raise ValueError(
                "original_2024_lgn_mode=True is incompatible with "
                "eccentricity-dependent LGN input"
            )
        self._validate_noise_parameters()
        self._validate_gain_control_parameters()
        self._validate_temporal_scale_distribution()
        self._validate_center_size_distribution()
        self._validate_temporal_compensation_coefficients()
        layout = self.parameters.get("spatial_layout")
        if layout is not None:
            if set(layout) != {"size", "density"}:
                raise ValueError("spatial_layout requires exactly size and density")
            size = numpy.asarray(layout.size, dtype=float)
            if (
                size.shape != (2,)
                or not numpy.all(numpy.isfinite(size))
                or numpy.any(size <= 0)
            ):
                raise ValueError(
                    "spatial_layout.size must contain two positive finite sizes"
                )
            if not numpy.isfinite(layout.density) or layout.density <= 0:
                raise ValueError("spatial_layout.density must be positive and finite")
            if int(numpy.prod(size) * layout.density) != number:
                raise ValueError(
                    "number_per_polarity must equal int(width * height * density)"
                )
            if self.parameters.center_size_log10_residual_sd != 0.0:
                raise ValueError("uniform spatial RFs require zero centre-size scatter")

        minimum_eccentricity = self.parameters.minimum_eccentricity_deg
        if (
            isinstance(minimum_eccentricity, bool)
            or not isinstance(minimum_eccentricity, numbers.Real)
            or not numpy.isfinite(minimum_eccentricity)
            or minimum_eccentricity < 0.0
        ):
            raise ValueError("minimum_eccentricity_deg must be nonnegative and finite")

        maximum_eccentricity = self.parameters.maximum_eccentricity_deg
        if maximum_eccentricity is not None and (
            isinstance(maximum_eccentricity, bool)
            or not isinstance(maximum_eccentricity, numbers.Real)
            or not numpy.isfinite(maximum_eccentricity)
            or maximum_eccentricity <= 0.0
        ):
            raise ValueError(
                "maximum_eccentricity_deg must be None or positive and finite"
            )
        pixel_size = self.parameters.visual_space_pixel_size_deg
        if pixel_size is not None and (
            isinstance(pixel_size, bool)
            or not isinstance(pixel_size, numbers.Real)
            or not numpy.isfinite(pixel_size)
            or pixel_size <= 0.0
        ):
            raise ValueError(
                "visual_space_pixel_size_deg must be None or positive and finite"
            )

        positive_finite_parameters = (
            (
                "minimum_samples_per_center_sigma",
                self.parameters.minimum_samples_per_center_sigma,
            ),
            ("receptive_field.width", self.parameters.receptive_field.width),
            ("receptive_field.height", self.parameters.receptive_field.height),
            (
                "receptive_field.temporal_resolution",
                self.parameters.receptive_field.temporal_resolution,
            ),
            ("receptive_field.duration", self.parameters.receptive_field.duration),
        )
        for name, value in positive_finite_parameters:
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Real)
                or not numpy.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be positive and finite")

    @staticmethod
    def _historical_abs_sum_normalization_denominator(receptive_field):
        """Return the historical denominator without changing the RF."""

        if receptive_field.factors is None:
            raw_abs_sum = numpy.abs(receptive_field.kernel).sum()
            # A dense quantized kernel already includes its old denominator.
            raw_abs_sum *= receptive_field.normalization_denominator
        else:
            spatial_components = []
            temporal_components = []
            for spatial, temporal in receptive_field.factors:
                if isinstance(spatial, tuple):
                    spatial = numpy.multiply.outer(*spatial)
                spatial_components.append(spatial)
                temporal_components.append(temporal)
            raw_abs_sum = 0.0
            for sample_index in range(receptive_field.shape[2]):
                plane = sum(
                    spatial * temporal[sample_index]
                    for spatial, temporal in zip(
                        spatial_components, temporal_components
                    )
                )
                raw_abs_sum += numpy.abs(plane).sum()

        volume_element = (
            receptive_field.spatial_resolution**2
            * receptive_field.temporal_resolution
        )
        if not numpy.isfinite(raw_abs_sum) or raw_abs_sum <= 0.0:
            raise ValueError("historical Cai97 RF has a nonpositive absolute sum")
        return raw_abs_sum / volume_element

    @staticmethod
    def _apply_historical_abs_sum_normalization(receptive_field):
        """Apply the legacy ``normalize_abs_sum`` and ``dx * dy * dt`` rule."""

        receptive_field.normalization_denominator = EccentricityDependentSpatioTemporalFilterRetinaLGN._historical_abs_sum_normalization_denominator(
            receptive_field
        )

    @staticmethod
    def _historical_cai97_cell_parameters(
        current_parameters, center_sigma, surround_sigma, temporal_scale
    ):
        """Map one selected cell's nominal SF/TF targets to the legacy RF."""

        desired_sf = cai97.dog_optimal_spatial_frequency(
            current_parameters.Ac,
            current_parameters.As,
            center_sigma,
            surround_sigma,
        )
        historical = ParameterSet(copy.deepcopy(_HISTORICAL_CAI97_RF_PARAMETERS))
        historical_reference_sf = cai97.dog_optimal_spatial_frequency(
            historical.Ac,
            historical.As,
            historical.sigma_c,
            historical.sigma_s,
        )
        spatial_scale = historical_reference_sf / desired_sf
        historical.sigma_c *= spatial_scale
        historical.sigma_s *= spatial_scale

        desired_tf = _ECCENTRIC_RF_REFERENCE_PREFERRED_TF_HZ / temporal_scale
        t_lsc = (desired_tf - _HISTORICAL_T_LSC_OFFSET_HZ) / _HISTORICAL_T_LSC_SLOPE_HZ
        if not numpy.isfinite(t_lsc) or t_lsc <= 0.0:
            raise ValueError(
                "historical Cai97 debug RF cannot preserve preferred TF "
                f"{desired_tf:g} Hz because legacy t_lsc={t_lsc:g}"
            )
        historical_temporal_scale = 1.0 / t_lsc
        for name in ("t1", "t2", "td"):
            historical[name] *= historical_temporal_scale
        for name in ("c1", "c2"):
            historical[name] /= historical_temporal_scale

        width = numpy.ceil(5.0 * historical.sigma_s / 2.0) * 2.0
        duration = 4.0 * abs(_HISTORICAL_CAI97_RF_PARAMETERS["t1"]) / t_lsc
        return historical, float(width), float(duration)

    def _validate_eccentricity_domain(self):
        if self.parameters.get("spatial_layout") is not None:
            layout = self.parameters.spatial_layout
            field = self.model.visual_field
            if field.location_x != 0.0 or field.location_y != 0.0:
                raise ValueError(
                    "uniform LGN currently requires a centred visual field"
                )
            if layout.size[0] > field.size_x or layout.size[1] > field.size_y:
                raise ValueError(
                    "uniform LGN rectangle must fit inside model.visual_field"
                )
            return
        if (
            self.parameters.minimum_eccentricity_deg
            >= self.topography.max_eccentricity_deg
        ):
            raise ValueError(
                "minimum_eccentricity_deg must be smaller than E_max "
                f"({self.topography.max_eccentricity_deg:g} deg)"
            )

    def _validate_temporal_scale_distribution(self):
        mode = self.parameters.get("temporal_scale_mode", "lognormal")
        scale = self.parameters.get("temporal_scale", 1.0)
        if mode not in ("constant", "uniform", "lognormal", "custom"):
            raise ValueError(
                "temporal_scale_mode must be 'lognormal', 'uniform' or 'custom'"
            )
        if (
            isinstance(scale, bool)
            or not isinstance(scale, numbers.Real)
            or not numpy.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("temporal_scale must be positive and finite")
        if mode in ("constant", "uniform", "custom"):
            return
        distribution = self.parameters.temporal_scale_distribution
        if distribution is None:
            return  # The canonical log-normal parameters are fixed in LGN code.
        for name in ("mu", "sigma", "lower_quantile", "upper_quantile"):
            value = distribution[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Real)
                or not numpy.isfinite(value)
            ):
                raise ValueError(f"temporal_scale_distribution.{name} must be finite")
        if distribution.sigma <= 0.0:
            raise ValueError(
                "temporal_scale_distribution.sigma must be positive and finite"
            )
        if not (0.0 < distribution.lower_quantile < distribution.upper_quantile < 1.0):
            raise ValueError(
                "temporal_scale_distribution quantiles must satisfy "
                "0 < lower_quantile < upper_quantile < 1"
            )

    def _validate_center_size_distribution(self):
        value = self.parameters.center_size_log10_residual_sd
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not numpy.isfinite(value)
            or value < 0.0
        ):
            raise ValueError(
                "center_size_log10_residual_sd must be nonnegative and finite"
            )
        truncation = self.parameters.center_size_truncation_sd
        if (
            isinstance(truncation, bool)
            or not isinstance(truncation, numbers.Real)
            or not numpy.isfinite(truncation)
            or truncation <= 0.0
        ):
            raise ValueError("center_size_truncation_sd must be positive and finite")

    def _validate_noise_parameters(self):
        for rf_type in ("X_ON", "X_OFF"):
            pair = self.parameters.noise[rf_type]
            for parameter_name in ("mean", "stdev"):
                value = pair[parameter_name]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, numbers.Real)
                    or not numpy.isfinite(value)
                ):
                    raise ValueError(f"noise.{rf_type}.{parameter_name} must be finite")
            if pair.stdev < 0.0:
                raise ValueError(f"noise.{rf_type}.stdev must be nonnegative")

    def _validate_gain_control_parameters(self):
        if (
            self.parameters.luminance_scaler_spatial_mean_units
            and self.parameters.debug_legacy_luminance_normalization
        ):
            raise ValueError(
                "luminance_scaler_spatial_mean_units=True requires full "
                "spatial-sum luminance (debug_legacy_luminance_normalization=False)"
            )
        nonlinear = self.parameters.gain_control.non_linear_gain
        for name, value in nonlinear.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Real)
                or not numpy.isfinite(value)
            ):
                raise ValueError(f"gain_control.non_linear_gain.{name} must be finite")
            if "scaler" in name and value <= 0.0:
                raise ValueError(
                    f"gain_control.non_linear_gain.{name} must be positive"
                )

    def _gain_control_parameters(
        self, rf_type, spatial_shape=None, historical_response_scale=None
    ):
        """Resolve polarity and scaler units for the effective quantized RF."""

        gain_control = copy.deepcopy(self.parameters.gain_control)
        nonlinear = gain_control.non_linear_gain
        suffix = "ON" if rf_type == "X_ON" else "OFF"
        nonlinear["luminance_gain"] = nonlinear[f"luminance_gain_{suffix}"]
        nonlinear["luminance_scaler"] = nonlinear[f"luminance_scaler_{suffix}"]
        for polarity in ("ON", "OFF"):
            del nonlinear[f"luminance_gain_{polarity}"]
            del nonlinear[f"luminance_scaler_{polarity}"]
        frame_gain = self.parameters.get("frame_luminance_gain", False)
        if self.parameters.luminance_scaler_spatial_mean_units and not frame_gain:
            if spatial_shape is None:
                raise ValueError("spatial_shape is required for mean-unit scalers")
            nonlinear.luminance_scaler *= int(spatial_shape[0]) * int(spatial_shape[1])
        if self.parameters.rf_scaler_historical_normalization_units:
            if historical_response_scale is None:
                raise ValueError(
                    "historical_response_scale is required for historical RF units"
                )
            nonlinear.contrast_scaler *= historical_response_scale
            if not frame_gain:
                nonlinear.luminance_scaler *= historical_response_scale
        return gain_control

    def _noise_parameters(self, rf_type):
        return self.parameters.noise[rf_type]

    # Names of the Cai97 parameters that shape the temporal kernel at the
    # spatial peak, on which the offline compensation design depends.
    _TEMPORAL_COMPENSATION_RF_PARAMETERS = (
        "Ac",
        "As",
        "K1",
        "K2",
        "c1",
        "c2",
        "t1",
        "t2",
        "n1",
        "n2",
        "td",
    )

    def _temporal_compensation_coefficients(self, rf_type):
        filter_parameters = self.parameters.temporal_compensation[rf_type]
        return (
            numpy.asarray(filter_parameters.b, dtype=float),
            numpy.asarray(filter_parameters.a, dtype=float),
        )

    def _validate_temporal_compensation_coefficients(self):
        """Check the optional compensation filter without needing a model."""

        settings = self.parameters.temporal_compensation
        if settings is None:
            return
        if (
            settings.sample_interval_ms
            != self.parameters.receptive_field.temporal_resolution
        ):
            raise ValueError(
                "temporal_compensation.sample_interval_ms must equal "
                "receptive_field.temporal_resolution"
            )
        for rf_type in ("X_ON", "X_OFF"):
            b, a = self._temporal_compensation_coefficients(rf_type)
            if b.ndim != 1 or a.ndim != 1 or not len(b) or not len(a):
                raise ValueError(
                    f"temporal_compensation.{rf_type} b and a must be non-empty lists"
                )
            if not (numpy.all(numpy.isfinite(b)) and numpy.all(numpy.isfinite(a))):
                raise ValueError(f"temporal_compensation.{rf_type} must be finite")
            if a[0] != 1.0:
                raise ValueError(f"temporal_compensation.{rf_type}.a[0] must be 1")
            if len(a) > 1 and numpy.any(numpy.abs(numpy.roots(a)) >= 1.0):
                raise ValueError(f"temporal_compensation.{rf_type} is unstable")
            # A constant RF-derived current must pass unchanged.
            if abs(b.sum() / a.sum() - 1.0) > 1e-9:
                raise ValueError(
                    f"temporal_compensation.{rf_type} must have unit DC gain "
                    "(sum(b) / sum(a) == 1)"
                )

    def _temporal_compensation_provenance(self):
        """Configuration the offline identification must have used."""

        receptive_field = self.parameters.receptive_field
        distribution = self.parameters.temporal_scale_distribution
        distribution_parameters = (
            distribution.as_dict()
            if distribution is not None
            else dict(lgn_temporal_scales.CANONICAL_LOGNORMAL_PARAMETERS)
        )
        profile = self.parameters.receptive_field_parameterization
        override = None
        if profile is not None or any(
            self.parameters[name]
            for name in (
                "debug_historical_cai97_receptive_field",
                "debug_legacy_luminance_normalization",
                "luminance_scaler_spatial_mean_units",
                "rf_scaler_historical_normalization_units",
            )
        ):
            # The nominal RF remains the population-selection reference when
            # a profile overrides the actual kernels. A canonical filter must
            # not silently pass validation against that reference alone.
            override = {
                "parameterization": None if profile is None else profile.as_dict(),
                **{
                    name: self.parameters[name]
                    for name in (
                        "debug_historical_cai97_receptive_field",
                        "debug_legacy_luminance_normalization",
                        "luminance_scaler_spatial_mean_units",
                        "rf_scaler_historical_normalization_units",
                        "linear_scaler",
                    )
                },
                "gain_control": self.parameters.gain_control.as_dict(),
            }
        return {
            "rf_configuration_override": override,
            "cell_model": self.parameters.cell.model,
            "cell_params": self.parameters.cell.params.as_dict(),
            "noise": {
                rf_type: {
                    "mean": float(self.parameters.noise[rf_type].mean),
                    "stdev": float(self.parameters.noise[rf_type].stdev),
                }
                for rf_type in ("X_ON", "X_OFF")
            },
            "time_step_ms": float(self.model.sim.get_time_step()),
            "temporal_resolution_ms": float(receptive_field.temporal_resolution),
            "receptive_field_duration_ms": float(receptive_field.duration),
            "temporal_rf_params": {
                name: float(receptive_field.func_params[name])
                for name in self._TEMPORAL_COMPENSATION_RF_PARAMETERS
            },
            "temporal_scale_distribution": (
                distribution_parameters
                if self.parameters.get("temporal_scale_mode", "lognormal")
                == "lognormal"
                and self.parameters.get("temporal_scale", 1.0) == 1.0
                else {
                    "mode": self.parameters.temporal_scale_mode,
                    "scale": self.parameters.temporal_scale,
                    "distribution": distribution_parameters,
                }
            ),
        }

    def _initialize_temporal_compensation(self):
        """Validate provenance and start each cell's filter at steady state.

        The LGN assumes the retina has viewed the background luminance since
        time minus infinity, so the filter history is initialized with each
        cell's steady background current rather than with the first injected
        sample. The first presented segment is therefore filtered exactly as
        if an infinitely long blank preceded it.
        """

        self._temporal_compensation_state = None
        settings = self.parameters.temporal_compensation
        if settings is None:
            return
        expected = self._temporal_compensation_provenance()
        recorded = settings.provenance.as_dict()
        for key, value in expected.items():
            if recorded.get(key) != value:
                raise ValueError(
                    f"temporal_compensation was identified for a different "
                    f"{key}; rerun fit_temporal_compensation.py for this "
                    "configuration"
                )
        self._temporal_compensation_state = OrderedDict()
        for rf_type in self.rf_types:
            b, a = self._temporal_compensation_coefficients(rf_type)
            background = numpy.array(
                [
                    cell.luminance_current(cell.null_response.luminance)
                    for cell in self.input_cells[rf_type]
                ],
                dtype=float,
            )
            self._temporal_compensation_state[rf_type] = numpy.outer(
                background, lfilter_zi(b, a)
            )

    def _apply_temporal_compensation(self, input_currents):
        """Filter each polarity's RF-derived currents, carrying the history.

        Every injected segment passes through here once, in simulation order,
        so the carried filter state makes segment-wise filtering identical to
        filtering one continuous recording. The Gaussian background current is
        generated separately and is never filtered.
        """

        if getattr(self, "_temporal_compensation_state", None) is None:
            return input_currents
        compensated = OrderedDict()
        for rf_type, currents in input_currents.items():
            if not currents:
                compensated[rf_type] = currents
                continue
            b, a = self._temporal_compensation_coefficients(rf_type)
            amplitudes = numpy.vstack([current["amplitudes"] for current in currents])
            filtered, self._temporal_compensation_state[rf_type] = lfilter(
                b, a, amplitudes, axis=1, zi=self._temporal_compensation_state[rf_type]
            )
            compensated[rf_type] = [
                dict(current, amplitudes=values)
                for current, values in zip(currents, filtered)
            ]
        return compensated

    def _validate_receptive_field_parameters(self):
        receptive_field = self.parameters.receptive_field
        try:
            rf_function = eval(receptive_field.func)
        except (AttributeError, NameError, SyntaxError, TypeError) as exc:
            raise ValueError(
                "eccentricity-dependent LGN input requires "
                "receptive_field.func to resolve to cai97.stRF_2d"
            ) from exc
        if rf_function is not cai97.stRF_2d:
            raise ValueError(
                "eccentricity-dependent LGN input supports only cai97.stRF_2d"
            )

        function_parameters = receptive_field.func_params
        missing = [
            name
            for name in (*_CAI97_RF_NUMERIC_PARAMETERS, "subtract_mean")
            if name not in function_parameters
        ]
        if missing:
            raise ValueError(
                "Cai97 receptive_field.func_params is missing required "
                f"parameters: {missing}"
            )
        for name in _CAI97_RF_NUMERIC_PARAMETERS:
            value = function_parameters[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Real)
                or not numpy.isfinite(value)
            ):
                raise ValueError(f"receptive_field.func_params.{name} must be finite")
        for name in ("sigma_c", "sigma_s"):
            if function_parameters[name] <= 0.0:
                raise ValueError(
                    f"receptive_field.func_params.{name} must be positive and finite"
                )
        if function_parameters.subtract_mean is not False:
            raise ValueError(
                "eccentricity-dependent LGN input requires "
                "receptive_field.func_params.subtract_mean=False"
            )
        profile = self.parameters.receptive_field_parameterization
        validate_rf_parameterization(profile, _CAI97_RF_NUMERIC_PARAMETERS)
        if self.parameters.get("spatial_layout") is not None and (
            profile is not None
            or self.parameters.debug_historical_cai97_receptive_field
        ):
            raise ValueError(
                "Uniform spatial mode uses receptive_field directly; leave "
                "receptive_field_parameterization=None and the historical debug RF disabled"
            )
        if (
            profile is not None
            and self.parameters.debug_historical_cai97_receptive_field
        ):
            raise ValueError(
                "Choose either an RF parameterization or the historical debug RF"
            )

    def _resolve_cell_receptive_field(self, rf_type, global_index):
        """Resolve effective RF geometry without changing the population plan."""
        plan = self._rf_parameters[rf_type]
        reference = self.parameters.receptive_field.func_params
        center = float(plan["center_sigmas_deg"][global_index])
        surround = float(plan["surround_sigmas_deg"][global_index])
        temporal_scale = float(plan["temporal_scales"][global_index])
        if self.parameters.debug_historical_cai97_receptive_field:
            parameters, width, duration = self._historical_cai97_cell_parameters(
                reference, center, surround, temporal_scale
            )
            return parameters, width, width, duration
        profile = self.parameters.receptive_field_parameterization
        duration = float(plan["durations_ms"][global_index])
        if profile is None:
            reference, duration = lgn_temporal_scales.scale_receptive_field(
                reference, self.parameters.receptive_field.duration, temporal_scale
            )
            temporal_scale = 1.0  # The user-facing function has already scaled the RF.
        return resolve_cai97_cell_parameters(
            reference,
            center,
            surround,
            temporal_scale,
            float(plan["widths_deg"][global_index]),
            float(plan["heights_deg"][global_index]),
            duration,
            profile,
        )

    def _initialize_noise_sources(self):
        sim = self.model.sim
        for rf_type in self.rf_types:
            sheet = self.sheets[rf_type]
            self.ncs_rng[rf_type] = []
            seeds = self._noise_seeds(rf_type, sheet.pop.size)

            if self.integrated_cs:
                for index, _ in enumerate(sheet.pop.all_cells):
                    if sheet.pop._mask_local[index]:
                        self.ncs_rng[rf_type].append(
                            numpy.random.RandomState(seed=seeds[index])
                        )
                continue

            self.scs[rf_type] = []
            self.ncs[rf_type] = []
            for index, lgn_cell in enumerate(sheet.pop.all_cells):
                step_source = sim.StepCurrentSource(times=[0.0], amplitudes=[0.0])
                if self.parameters.mpi_reproducible_noise:
                    noise_source = sim.StepCurrentSource(times=[0.0], amplitudes=[0.0])
                else:
                    noise_source = sim.NoisyCurrentSource(
                        **self._noise_parameters(rf_type)
                    )

                if sheet.pop._mask_local[index]:
                    self.ncs_rng[rf_type].append(
                        numpy.random.RandomState(seed=seeds[index])
                    )
                    self.scs[rf_type].append(step_source)
                    self.ncs[rf_type].append(noise_source)
                lgn_cell.inject(step_source)
                lgn_cell.inject(noise_source)

    def _noise_seeds(self, rf_type, population_size):
        """Return per-cell current-source seeds for one polarity."""

        source_indices = self.population_plan[rf_type]["source_indices"]
        if source_indices.shape != (population_size,):
            raise AssertionError(
                "population plan source indices do not match constructed population"
            )
        source_size = self._population_plan_source_sizes[rf_type]
        return mozaik.get_seeds((source_size,))[source_indices]

    def _initialize_receptive_fields(self):
        receptive_field = self.parameters.receptive_field
        function_parameters = receptive_field.func_params
        reference_center_sigma = float(function_parameters.sigma_c)
        reference_surround_sigma = float(function_parameters.sigma_s)
        rf_parameters = OrderedDict()
        all_center_sigmas = []
        all_eccentricities = []
        for rf_type in self.rf_types:
            planned = self.population_plan[rf_type]
            if not numpy.array_equal(
                self.sheets[rf_type].canonical_positions_deg,
                planned["positions_deg"],
            ):
                raise AssertionError(
                    "retinal sheet positions differ from the population plan"
                )
            eccentricities = planned["eccentricities_deg"]
            center_sigmas = planned["center_sigmas_deg"]
            scales = center_sigmas / reference_center_sigma
            temporal_scales = planned["temporal_scales"]
            if (
                self.parameters.receptive_field_parameterization is None
                and not self.parameters.debug_historical_cai97_receptive_field
            ):
                durations_ms = numpy.array(
                    [
                        lgn_temporal_scales.scale_receptive_field(
                            function_parameters, receptive_field.duration, float(scale)
                        )[1]
                        for scale in temporal_scales
                    ]
                )
            else:
                durations_ms = receptive_field.duration * temporal_scales
            if numpy.any(~numpy.isfinite(durations_ms) | (durations_ms <= 0)):
                raise ValueError("Scaled RF durations must be positive and finite")
            temporal_samples = numpy.ceil(
                durations_ms / receptive_field.temporal_resolution
            ).astype(int)
            parameters = {
                "eccentricities_deg": eccentricities,
                "center_sigmas_deg": center_sigmas,
                "surround_sigmas_deg": scales * reference_surround_sigma,
                "scales": scales,
                "widths_deg": scales * receptive_field.width,
                "heights_deg": scales * receptive_field.height,
                "temporal_scales": temporal_scales,
                "durations_ms": durations_ms,
                "temporal_samples": temporal_samples,
            }
            for values in parameters.values():
                values.setflags(write=False)
            rf_parameters[rf_type] = parameters
            all_center_sigmas.append(center_sigmas)
            all_eccentricities.append(eccentricities)
        self._rf_parameters = rf_parameters

        # The resolution comes from the smallest centre sigma this
        # configuration can produce, not from the smallest one this draw
        # happened to produce. The scatter is truncated, so that bound exists
        # and depends only on the domain, the residual spread, and the
        # truncation width. Deriving it here keeps the stimulus grid identical
        # across seeds and across number_per_polarity, at the cost of a grid
        # slightly finer than the realized population strictly requires.
        if self.parameters.get("spatial_layout") is None:
            minimum_center_sigma, _ = self.topography.center_sigma_bounds_deg(
                self.parameters.center_size_log10_residual_sd,
                self.parameters.center_size_truncation_sd,
                self.parameters.minimum_eccentricity_deg,
            )
        else:
            minimum_center_sigma = reference_center_sigma
        maximum_pixel_size = (
            minimum_center_sigma / self.parameters.minimum_samples_per_center_sigma
        )
        self.maximum_visual_space_pixel_size_deg = maximum_pixel_size
        configured_pixel_size = self.parameters.visual_space_pixel_size_deg
        if configured_pixel_size is None:
            self.visual_space_resolution_deg = _round_down_to_two_significant_digits(
                maximum_pixel_size
            )
        else:
            if configured_pixel_size > maximum_pixel_size:
                raise ValueError(
                    "visual_space_pixel_size_deg is too coarse for "
                    "minimum_samples_per_center_sigma: configured "
                    f"{configured_pixel_size:g} deg/pixel, maximum "
                    f"{maximum_pixel_size:g} deg/pixel"
                )
            self.visual_space_resolution_deg = float(configured_pixel_size)
        for center_sigmas in all_center_sigmas:
            samples_per_sigma = center_sigmas / self.visual_space_resolution_deg
            if numpy.any(
                samples_per_sigma + 1e-12
                < self.parameters.minimum_samples_per_center_sigma
            ):
                raise AssertionError(
                    "derived visual-space resolution violates the configured "
                    "minimum samples per centre sigma"
                )

        global_shapes = []
        estimated_dense_local_bytes = 0
        estimated_factorized_local_bytes = 0
        for rf_type in self.rf_types:
            parameters = rf_parameters[rf_type]
            horizontal_samples = numpy.ceil(
                parameters["widths_deg"] / self.visual_space_resolution_deg
            ).astype(int)
            vertical_samples = numpy.ceil(
                parameters["heights_deg"] / self.visual_space_resolution_deg
            ).astype(int)
            shapes = numpy.column_stack(
                (
                    vertical_samples,
                    horizontal_samples,
                    parameters["temporal_samples"],
                )
            )
            global_shapes.extend(map(tuple, shapes))
            local_mask = self.sheets[rf_type].pop._mask_local
            local_shapes = shapes[local_mask]
            estimated_dense_local_bytes += int(
                2
                * numpy.sum(numpy.prod(local_shapes, axis=1))
                * numpy.dtype(float).itemsize
            )
            # Cai97 currently uses two centre/surround factors. The storage
            # model remains general; this estimate describes that current use.
            estimated_factorized_local_bytes += int(
                numpy.sum(
                    2 * local_shapes[:, 0]
                    + 2 * local_shapes[:, 1]
                    + 5 * local_shapes[:, 2]
                    + 2
                )
                * numpy.dtype(float).itemsize
            )

        all_surround_sigmas = [
            values["surround_sigmas_deg"] for values in rf_parameters.values()
        ]
        global_counts = {
            rf_type: int(self.sheets[rf_type].pop.size) for rf_type in self.rf_types
        }
        local_counts = {
            rf_type: int(numpy.count_nonzero(self.sheets[rf_type].pop._mask_local))
            for rf_type in self.rf_types
        }
        logger.info(
            "Per-cell LGN RF plan: radial extent=[%g, %g) deg; user cap=%s; "
            "resolved mapping cap=%g deg; eccentricity range=[%g, %g] "
            "deg; centre sigma range=[%g, %g] deg; surround sigma "
            "range=[%g, %g] deg; resolution=%g deg/pixel; kernel shape "
            "range=%s..%s; estimated local RF/operator array memory=%.3f MiB "
            "(dense reference %.3f MiB); global counts=%s; local counts=%s",
            self.parameters.minimum_eccentricity_deg,
            (
                self.topography.max_eccentricity_deg
                if self.topography is not None
                else numpy.hypot(*self.parameters.spatial_layout.size) / 2
            ),
            (
                self.topography.user_cap_eccentricity_deg
                if self.topography is not None
                else None
            ),
            (
                self.topography._resolved_mapping_cap_eccentricity_deg
                if self.topography is not None
                else 0.0
            ),
            min(float(numpy.min(values)) for values in all_eccentricities),
            max(float(numpy.max(values)) for values in all_eccentricities),
            min(float(numpy.min(values)) for values in all_center_sigmas),
            max(float(numpy.max(values)) for values in all_center_sigmas),
            min(float(numpy.min(values)) for values in all_surround_sigmas),
            max(float(numpy.max(values)) for values in all_surround_sigmas),
            self.visual_space_resolution_deg,
            min(global_shapes),
            max(global_shapes),
            estimated_factorized_local_bytes / 2**20,
            estimated_dense_local_bytes / 2**20,
            global_counts,
            local_counts,
        )

        self.input_cells = OrderedDict()
        rf_function = cai97.stRF_2d
        for rf_type in self.rf_types:
            self.input_cells[rf_type] = []
            positions = self.sheets[rf_type].canonical_positions_deg
            for global_index in numpy.flatnonzero(self.sheets[rf_type].pop._mask_local):
                (
                    per_cell_parameters,
                    rf_width,
                    rf_height,
                    rf_duration,
                ) = self._resolve_cell_receptive_field(rf_type, global_index)
                receptive_field_for_cell = SpatioTemporalReceptiveField(
                    rf_function,
                    per_cell_parameters,
                    rf_width,
                    rf_height,
                    rf_duration,
                    polarity=1.0 if rf_type == "X_ON" else -1.0,
                )
                receptive_field_for_cell.quantize(
                    self.visual_space_resolution_deg,
                    self.visual_space_resolution_deg,
                    receptive_field.temporal_resolution,
                    use_factorization=True,
                )
                if (
                    self.parameters.debug_historical_cai97_receptive_field
                    and not self.parameters.rf_scaler_historical_normalization_units
                ):
                    self._apply_historical_abs_sum_normalization(
                        receptive_field_for_cell
                    )
                historical_response_scale = None
                if self.parameters.rf_scaler_historical_normalization_units:
                    historical_response_scale = (
                        self._historical_abs_sum_normalization_denominator(
                            receptive_field_for_cell
                        )
                        / receptive_field_for_cell.normalization_denominator
                    )
                expected_shape = (
                    int(numpy.ceil(rf_height / self.visual_space_resolution_deg)),
                    int(numpy.ceil(rf_width / self.visual_space_resolution_deg)),
                    int(numpy.ceil(rf_duration / receptive_field.temporal_resolution)),
                )
                if receptive_field_for_cell.shape != expected_shape:
                    raise AssertionError(
                        "per-cell RF quantization did not produce the "
                        "documented ceil-derived kernel shape"
                    )
                self.input_cells[rf_type].append(
                    EccentricityDependentCellWithReceptiveField(
                        positions[0, global_index],
                        positions[1, global_index],
                        receptive_field_for_cell,
                        self._gain_control_parameters(
                            rf_type,
                            receptive_field_for_cell.shape[:2],
                            historical_response_scale,
                        ),
                        self.model.input_space,
                        False,
                        debug_legacy_luminance_normalization=(
                            self.parameters.debug_legacy_luminance_normalization
                        ),
                        frame_luminance_gain=self.parameters.get(
                            "frame_luminance_gain", False
                        ),
                    )
                )

    def create_contrast_rate_model(
        self, version="A", *, gain_before_temporal_filter=True, contrast_tau_ms=None
    ):
        """Create an independent, deterministic readout of this population's RFs.

        Call ``calculate_rates(duration_ms)`` after adding stimuli to the input
        space, or with an empty space for a blank. The duration must be a whole
        number of visual frames. The readout owns its contrast and RF history.

        By default, gain scales each input frame before its RF response
        accumulates, with 25 ms contrast-energy smoothing. Setting
        ``contrast_tau_ms=50`` selects the validated 50 ms population calibration. Use
        ``gain_before_temporal_filter=False`` for output gain or
        ``contrast_tau_ms=0`` for the current frame's contrast energy.
        """
        from mozaik.models.vision.lgn_contrast import PopulationContrastRate

        return PopulationContrastRate(
            self,
            version,
            gain_before_temporal_filter=gain_before_temporal_filter,
            contrast_tau_ms=contrast_tau_ms,
        )

    def _initialize_population_contrast(self):
        from mozaik.models.vision.lgn_contrast import (
            CALIBRATED_TAU_MS,
            PopulationContrastCurrentGain,
            _population_tunings,
            load_current_calibration,
        )

        actual = self._temporal_compensation_provenance()
        calibration = load_current_calibration(
            actual["cell_model"], actual["cell_params"]
        )
        recorded = calibration["temporal_compensation"]["provenance"]
        for key in (
            "cell_model",
            "cell_params",
            "noise",
            "time_step_ms",
            "temporal_resolution_ms",
        ):
            if actual[key] != recorded[key]:
                raise ValueError(
                    f"The population contrast current lookup was measured for a different {key}"
                )
        for polarity in self.rf_types:
            fitted = calibration["temporal_compensation"][polarity]
            coefficients = self.parameters.temporal_compensation[polarity]
            if coefficients.b != fitted["b"] or coefficients.a != fitted["a"]:
                raise ValueError(
                    "The population contrast current lookup requires its fitted temporal compensation"
                )
        scaler = self.parameters.linear_scaler
        if not numpy.isfinite(scaler) or scaler <= 0.0:
            raise ValueError(
                "Population contrast requires a positive finite linear_scaler"
            )

        frame_ms = self.model.input_space.update_interval
        self.population_contrast_tuning = _population_tunings(
            self, self.parameters.population_contrast, frame_ms, CALIBRATED_TAU_MS
        )
        for polarity, cells in self.input_cells.items():
            lookup = calibration["f1_to_current"][polarity]
            for cell, tuning in zip(
                cells, self.population_contrast_tuning[polarity], strict=True
            ):
                cell.population_contrast_gain = PopulationContrastCurrentGain(
                    cell.receptive_field, tuning, lookup, frame_ms, scaler
                )

    def _reset_rf_history(self, offset):
        if offset == 0 and self.model.parameters.get("reset", False):
            for cells in self.input_cells.values():
                for cell in cells:
                    cell.filter_state = None
                    if cell.population_contrast_gain is not None:
                        cell.population_contrast_gain.reset()
            self._initialize_temporal_compensation()

    def _validate_population_contrast_duration(self, duration):
        frame_count = duration / self.model.input_space.update_interval
        if (
            not numpy.isfinite(frame_count)
            or frame_count < 0
            or not numpy.isclose(frame_count, round(frame_count), rtol=0.0, atol=1e-8)
        ):
            raise ValueError(
                "Population contrast requires durations that are nonnegative multiples of the visual frame interval"
            )

    def process_input(self, visual_space, stimulus, duration=None, offset=0):
        population_contrast = self.parameters.get("population_contrast") is not None
        if population_contrast or self.parameters.get("frame_luminance_gain", False):
            if duration is None:
                duration = visual_space.get_maximum_duration()
            if population_contrast:
                self._validate_population_contrast_duration(duration)
            self._reset_rf_history(offset)
        return SpatioTemporalFilterRetinaLGN.process_input(
            self, visual_space, stimulus, duration, offset
        )

    def inject_currents(self, input_currents, duration=None, offset=0):
        # Stimulus and blank segments both arrive here once, in order.
        if duration == 0 and (
            self.parameters.get("population_contrast") is not None
            or self.parameters.get("frame_luminance_gain", False)
        ):
            return
        input_currents = self._apply_temporal_compensation(input_currents)
        return SpatioTemporalFilterRetinaLGN.inject_currents(
            self, input_currents, duration, offset
        )

    def calculate_null_input(self, duration=None):
        population_contrast = self.parameters.get("population_contrast") is not None
        if population_contrast:
            self._validate_population_contrast_duration(duration)
        currents = SpatioTemporalFilterRetinaLGN.calculate_null_input(self, duration)
        if population_contrast:
            for cells in self.input_cells.values():
                for cell in cells:
                    cell.population_contrast_gain.advance_blank(duration)
        return currents

    def provide_null_input(self, visual_space, duration=None, offset=0):
        population_contrast = self.parameters.get("population_contrast") is not None
        if population_contrast:
            self._validate_population_contrast_duration(duration)
        if population_contrast or self.parameters.get("frame_luminance_gain", False):
            self._reset_rf_history(offset)
        self.inject_currents(self.calculate_null_input(duration), duration, offset)

    def calculate_kernel_responses(self, visual_space, duration):
        if self.parameters.get("population_contrast") is not None:
            if duration is None:
                duration = visual_space.get_maximum_duration()
            self._validate_population_contrast_duration(duration)
        return SpatioTemporalFilterRetinaLGN.calculate_kernel_responses(
            self, visual_space, duration
        )

    def _calculate_input_currents(self, kernel_responses=None):
        return SpatioTemporalFilterRetinaLGN._calculate_input_currents(
            self, kernel_responses
        )
