"""Functions for a Bayesian model of a batch fermentation with Monod kinetics.

The model describes measurements of biomass, substrate and product amounts
(g) in a fermenter at each of the timepoints in TIMEPOINTS (h). VOLUME gives
the fermenter's volume (L). The module monod provides the function
get_expected_data, which handles kinetics and simulation, so you don't need
to worry about these. The focus here is on generic aspects of Bayesian
statistical modelling.

Fill in get_log_prior, get_log_likelihood and get_joint_log_density. After
each one, run `uv run pytest` to check it. When all the tests pass, run
`uv run python scripts/fit_fermentation.py` to fit the model to some
simulated measurements.
"""

import jax
from jax import numpy as jnp
from jax.scipy.stats import norm
from jaxtyping import Array, Float, ScalarLike

from course_exercises.monod import (
    LogParameters,
    exponentiate_parameters,
    get_expected_data,
)

Y0: Float[Array, " 3"] = jnp.array([0.01, 0.5, 0.0])
TIMEPOINTS: Float[Array, " n_timepoint"] = jnp.linspace(0.01, 8.0, 10)
VOLUME: ScalarLike = 2.0
SIGMA_Y: ScalarLike = 0.2
PRIOR_LOC = LogParameters(
    log_mu_max=jnp.log(1.5),
    log_ks=jnp.log(0.25),
    log_production_rate=jnp.log(0.3),
    log_Y_xs=jnp.log(0.5),
    log_Y_ps=jnp.log(0.8),
)
PRIOR_SCALE = LogParameters(
    log_mu_max=jnp.array(0.1),
    log_ks=jnp.array(0.5),
    log_production_rate=jnp.array(1.0),
    log_Y_xs=jnp.array(0.5),
    log_Y_ps=jnp.array(0.2),
)


def get_log_prior(log_parameters: LogParameters) -> Float[Array, ""]:
    """Get the log prior density of the log-scale kinetic parameters.

    Each parameter has a normal prior with location from PRIOR_LOC and scale
    from PRIOR_SCALE.

    Hint: jax.tree.map can apply a function to matching fields of several
    LogParameters.

    :param log_parameters: Natural logarithm of each kinetic parameter.
    :returns: The total log prior density.
    """
    log_densities = jax.tree.map(
        norm.logpdf,
        log_parameters,
        PRIOR_LOC,
        PRIOR_SCALE,
    )
    return sum(jax.tree.leaves(log_densities))


def get_log_likelihood(
    observed_measurements: Float[Array, "n_timepoint 3"],
    expected_measurements: Float[Array, "n_timepoint 3"],
) -> Float[Array, ""]:
    """Get the log likelihood for an array of measurements.

    The array contains measured amounts of biomass, substrate and product at
    each timepoint. The logarithm of each measurement has a normal
    distribution with location equal to the logarithm of its expected value
    and scale SIGMA_Y.

    :param observed_measurements: Array of observed measurements with shape
        (n_timepoint, 3).
    :param expected_measurements: Array of expected measurements with shape
        (n_timepoint, 3).
    :returns: The total log likelihood, as a single number.
    """
    return norm.logpdf(
        jnp.log(observed_measurements),
        jnp.log(expected_measurements),
        SIGMA_Y,
    ).sum()


def get_joint_log_density(
    log_parameters: LogParameters,
    observed_measurements: Float[Array, "n_timepoint 3"],
) -> Float[Array, ""]:
    """Get the joint log density for some log-scale parameters and measurements.

    The joint log density adds the log prior density of the parameters to the
    log likelihood of the measurements.

    Hint: to get the expected measurements, exponentiate the parameters with
    monod.exponentiate_parameters, then pass them to monod.get_expected_data
    along with Y0, TIMEPOINTS and VOLUME.

    :param log_parameters: Natural logarithm of each kinetic parameter.
    :param observed_measurements: Array of observed measurements with shape
        (n_timepoint, 3).
    :returns: The joint log density, as a single number.
    """
    parameters = exponentiate_parameters(log_parameters)
    expected_measurements = get_expected_data(
        parameters,
        Y0,
        TIMEPOINTS,
        VOLUME,
    )
    return get_log_prior(log_parameters) + get_log_likelihood(
        observed_measurements,
        expected_measurements,
    )
