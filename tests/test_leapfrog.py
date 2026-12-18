import jax
import numpy as np
import pytest
from blackjax.mcmc.integrators import new_integrator_state, velocity_verlet
from jax import numpy as jnp

from course_exercises.leapfrog import (
    get_hamiltonian,
    get_standard_normal_log_density,
    take_hmc_step,
    take_leapfrog_step,
)

POSITION = jnp.array([0.5, -1.2, 2.0])
MOMENTUM = jnp.array([1.1, 0.3, -0.7])
STEP_SIZE = 0.1


def get_quartic_log_density(position):
    return -0.5 * jnp.sum(position**2) - 0.1 * jnp.sum(position**4)


def get_energy(position, momentum, log_density_fn):
    return -log_density_fn(position) + 0.5 * jnp.sum(momentum**2)


def take_leapfrog_steps(position, momentum, log_density_fn, n_steps):
    def body(_, state):
        return take_leapfrog_step(*state, log_density_fn, STEP_SIZE)

    return jax.lax.fori_loop(0, n_steps, body, (position, momentum))


@pytest.mark.parametrize(
    "log_density_fn",
    [get_standard_normal_log_density, get_quartic_log_density],
)
def test_take_leapfrog_step_matches_blackjax(log_density_fn):
    position, momentum = take_leapfrog_step(
        POSITION,
        MOMENTUM,
        log_density_fn,
        STEP_SIZE,
    )
    integrator = velocity_verlet(log_density_fn, lambda p: 0.5 * jnp.sum(p**2))
    expected = integrator(
        new_integrator_state(log_density_fn, POSITION, MOMENTUM),
        STEP_SIZE,
    )
    np.testing.assert_allclose(position, expected.position, atol=1e-5)
    np.testing.assert_allclose(momentum, expected.momentum, atol=1e-5)


@pytest.mark.parametrize(
    "log_density_fn",
    [get_standard_normal_log_density, get_quartic_log_density],
)
def test_take_leapfrog_step_is_reversible(log_density_fn):
    position, momentum = take_leapfrog_steps(
        POSITION,
        MOMENTUM,
        log_density_fn,
        50,
    )
    position, momentum = take_leapfrog_steps(
        position,
        -momentum,
        log_density_fn,
        50,
    )
    np.testing.assert_allclose(position, POSITION, atol=1e-4)
    np.testing.assert_allclose(-momentum, MOMENTUM, atol=1e-4)


@pytest.mark.parametrize(
    "log_density_fn",
    [get_standard_normal_log_density, get_quartic_log_density],
)
def test_take_leapfrog_step_conserves_energy(log_density_fn):
    start = get_energy(POSITION, MOMENTUM, log_density_fn)
    position, momentum = POSITION, MOMENTUM
    for _ in range(10):
        position, momentum = take_leapfrog_steps(
            position,
            momentum,
            log_density_fn,
            100,
        )
        end = get_energy(position, momentum, log_density_fn)
        assert float(end) == pytest.approx(float(start), rel=0.01)


@pytest.mark.parametrize(
    "log_density_fn",
    [get_standard_normal_log_density, get_quartic_log_density],
)
def test_get_hamiltonian(log_density_fn):
    result = get_hamiltonian(POSITION, MOMENTUM, log_density_fn)
    expected = get_energy(POSITION, MOMENTUM, log_density_fn)
    assert float(result) == pytest.approx(float(expected), rel=1e-5)


def sample_hmc(log_density_fn, step_size, n_steps, n_draws):
    def body(position, key):
        position = take_hmc_step(
            key,
            position,
            log_density_fn,
            step_size,
            n_steps,
        )
        return position, position

    keys = jax.random.split(jax.random.key(0), n_draws)
    _, draws = jax.jit(lambda q: jax.lax.scan(body, q, keys))(POSITION)
    return np.asarray(draws)


def test_take_hmc_step_samples_standard_normal():
    draws = sample_hmc(get_standard_normal_log_density, 1.5, 3, 4000)[500:]
    assert draws.mean(axis=0) == pytest.approx(np.zeros(3), abs=0.15)
    assert draws.std(axis=0) == pytest.approx(np.ones(3), abs=0.1)
