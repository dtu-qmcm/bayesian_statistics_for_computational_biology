"""Functions for Hamiltonian Monte Carlo with a leapfrog integrator.

The function take_leapfrog_step runs, but it contains two mistakes. Fix it
first, then fill in get_hamiltonian and take_hmc_step. After each one, run
`uv run pytest` to check it.

All functions use an identity mass matrix, so the kinetic energy of a
momentum vector p is half the sum of the squares of p's elements.
"""

from collections.abc import Callable

import jax
from jax import numpy as jnp
from jaxtyping import Array, Float, Key, ScalarLike

LogDensityFn = Callable[[Float[Array, " n_dim"]], Float[Array, ""]]


def get_standard_normal_log_density(
    position: Float[Array, " n_dim"],
) -> Float[Array, ""]:
    """Get the log density of a standard normal distribution, up to a constant.

    :param position: Array of positions with shape (n_dim,).
    :returns: The log density, as a single number.
    """
    return -0.5 * jnp.sum(position**2)


def take_leapfrog_step(
    position: Float[Array, " n_dim"],
    momentum: Float[Array, " n_dim"],
    log_density_fn: LogDensityFn,
    step_size: ScalarLike,
) -> tuple[Float[Array, " n_dim"], Float[Array, " n_dim"]]:
    """Take one leapfrog step through position and momentum space.

    A leapfrog step updates the momentum for half a step, then the position
    for a full step, then the momentum for another half step.

    Hint: the gradient of the log density points towards higher density.

    :param position: Array of positions with shape (n_dim,).
    :param momentum: Array of momenta with shape (n_dim,).
    :param log_density_fn: Function that takes a position and returns the
        log density of the target distribution.
    :param step_size: Length of the step.
    :returns: The new position and the new momentum.
    """
    get_gradient = jax.grad(log_density_fn)
    momentum = momentum + 0.5 * step_size * get_gradient(position)
    position = position + step_size * momentum
    momentum = momentum + 0.5 * step_size * get_gradient(position)
    return position, momentum


def get_hamiltonian(
    position: Float[Array, " n_dim"],
    momentum: Float[Array, " n_dim"],
    log_density_fn: LogDensityFn,
) -> Float[Array, ""]:
    """Get the total energy of a position and momentum.

    The total energy adds the potential energy, which is the negative log
    density at the position, to the kinetic energy of the momentum.

    :param position: Array of positions with shape (n_dim,).
    :param momentum: Array of momenta with shape (n_dim,).
    :param log_density_fn: Function that takes a position and returns the
        log density of the target distribution.
    :returns: The total energy, as a single number.
    """
    return -log_density_fn(position) + 0.5 * jnp.sum(momentum**2)


def take_hmc_step(
    key: Key[Array, ""],
    position: Float[Array, " n_dim"],
    log_density_fn: LogDensityFn,
    step_size: ScalarLike,
    n_steps: int,
) -> Float[Array, " n_dim"]:
    """Take one step of Hamiltonian Monte Carlo.

    The step draws a momentum from a standard normal distribution, takes
    n_steps leapfrog steps, then accepts the new position with probability
    min(1, exp(h_start - h_end)), where h_start and h_end are the total
    energies before and after the leapfrog steps. If the new position is not
    accepted, the step returns the old one.

    Hint: use jax.random.split to get two keys, one for drawing the momentum
    and one for deciding whether to accept. Use jnp.where rather than an if
    statement to choose between the new and old positions.

    :param key: JAX random key.
    :param position: Array of positions with shape (n_dim,).
    :param log_density_fn: Function that takes a position and returns the
        log density of the target distribution.
    :param step_size: Length of each leapfrog step.
    :param n_steps: Number of leapfrog steps.
    :returns: The position after the step.
    """
    momentum_key, accept_key = jax.random.split(key)
    momentum = jax.random.normal(momentum_key, position.shape)
    h_start = get_hamiltonian(position, momentum, log_density_fn)
    new_position, new_momentum = position, momentum
    for _ in range(n_steps):
        new_position, new_momentum = take_leapfrog_step(
            new_position,
            new_momentum,
            log_density_fn,
            step_size,
        )
    h_end = get_hamiltonian(new_position, new_momentum, log_density_fn)
    accept_prob = jnp.minimum(1.0, jnp.exp(h_start - h_end))
    accept = jax.random.uniform(accept_key) < accept_prob
    return jnp.where(accept, new_position, position)
