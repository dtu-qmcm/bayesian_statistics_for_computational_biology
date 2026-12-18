"""TODO"""

from jax import numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from course_exercises.monod import LogParameters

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
    from PRIOR_SCALE. Hint: jax.tree.map can apply a function to matching
    fields of several LogParameters.

    :param log_parameters: Natural logarithm of each kinetic parameter.
    :returns: The total log prior density.
    """
    raise NotImplementedError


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
    raise NotImplementedError


def get_joint_log_density(
    log_parameters: LogParameters,
    observed: Float[Array, "n_timepoint 3"],
) -> Float[Array, ""]:
    """TODO

    :param log_parameters:
    :param observed:
    :returns:
    """
    raise NotImplementedError
