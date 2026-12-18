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
    """TODO

    :param log_parameters:
    """
    raise NotImplementedError


def get_log_likelihood(
    observed: Float[Array, "n_timepoint 3"],
    expected: Float[Array, "n_timepoint 3"],
) -> Float[Array, ""]:
    """TODO

    :param observed:
    :param expected:
    """
    raise NotImplementedError


def get_joint_log_density(
    log_parameters: LogParameters,
    observed: Float[Array, "n_timepoint 3"],
) -> Float[Array, ""]:
    """TODO

    :param log_parameters:
    :param observed:
    """
    raise NotImplementedError
