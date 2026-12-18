import numpy as np
import pytest
from jax import numpy as jnp
from scipy.stats import lognorm, norm

from course_exercises import fermentation
from course_exercises.monod import (
    LogParameters,
    exponentiate_parameters,
    get_expected_data,
)

LOG_PARAMETERS = LogParameters(
    log_mu_max=jnp.log(1.4),
    log_ks=jnp.log(0.3),
    log_production_rate=jnp.log(0.25),
    log_Y_xs=jnp.log(0.55),
    log_Y_ps=jnp.log(0.7),
)
OTHER_LOG_PARAMETERS = LogParameters(
    log_mu_max=jnp.log(1.6),
    log_ks=jnp.log(0.2),
    log_production_rate=jnp.log(0.35),
    log_Y_xs=jnp.log(0.45),
    log_Y_ps=jnp.log(0.9),
)
PRIOR_LOC = np.log([1.5, 0.25, 0.3, 0.5, 0.8])
PRIOR_SCALE = np.array([0.1, 0.5, 1.0, 0.5, 0.2])


def get_expected_measurements(log_parameters):
    return np.asarray(
        get_expected_data(
            exponentiate_parameters(log_parameters),
            fermentation.Y0,
            fermentation.TIMEPOINTS,
            fermentation.VOLUME,
        ),
    )


EXPECTED = get_expected_measurements(LOG_PARAMETERS)
OTHER_EXPECTED = get_expected_measurements(OTHER_LOG_PARAMETERS)
OBSERVED = EXPECTED * np.exp(
    0.2 * np.random.default_rng(0).standard_normal(EXPECTED.shape),
)


def get_scipy_log_prior(log_parameters):
    values = np.array([float(v) for v in log_parameters.__dict__.values()])
    return norm.logpdf(values, PRIOR_LOC, PRIOR_SCALE).sum()


def get_scipy_log_likelihood(observed, expected):
    return lognorm.logpdf(observed, s=0.2, scale=expected).sum()


def test_get_log_prior_matches_scipy():
    assert fermentation.get_log_prior(LOG_PARAMETERS) == pytest.approx(
        get_scipy_log_prior(LOG_PARAMETERS),
        rel=1e-5,
    )


def test_get_log_prior_peaks_at_prior_location():
    peak = fermentation.get_log_prior(fermentation.PRIOR_LOC)
    assert peak > fermentation.get_log_prior(LOG_PARAMETERS)


def test_get_log_likelihood_is_proportional_to_lognormal():
    difference = fermentation.get_log_likelihood(
        OBSERVED,
        EXPECTED,
    ) - fermentation.get_log_likelihood(OBSERVED, OTHER_EXPECTED)
    scipy_difference = get_scipy_log_likelihood(
        OBSERVED,
        EXPECTED,
    ) - get_scipy_log_likelihood(OBSERVED, OTHER_EXPECTED)
    assert difference == pytest.approx(scipy_difference, rel=1e-4)


def test_get_log_likelihood_prefers_good_fit():
    good = fermentation.get_log_likelihood(OBSERVED, EXPECTED)
    bad = fermentation.get_log_likelihood(OBSERVED, OTHER_EXPECTED)
    assert good > bad


def test_get_joint_log_density_adds_prior_to_likelihood():
    joint = fermentation.get_joint_log_density(LOG_PARAMETERS, OBSERVED)
    likelihood = fermentation.get_log_likelihood(OBSERVED, EXPECTED)
    assert joint - likelihood == pytest.approx(
        get_scipy_log_prior(LOG_PARAMETERS),
        abs=1e-3,
    )
