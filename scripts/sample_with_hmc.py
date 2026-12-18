"""Sample a standard normal distribution with your own HMC sampler.

Run this script after completing the functions in course_exercises.leapfrog.
It runs one chain of take_hmc_step, then prints some summaries of the draws in
each dimension and the share of steps that moved.
"""

import jax
import numpy as np
from jax import numpy as jnp

from course_exercises.leapfrog import (
    get_standard_normal_log_density,
    take_hmc_step,
)

SEED = 1234
N_DIM = 3
N_DRAWS = 4000
N_WARMUP = 500
STEP_SIZE = 1.5
N_STEPS = 3


def sample_chain() -> np.ndarray:
    def body(position, key):
        position = take_hmc_step(
            key,
            position,
            get_standard_normal_log_density,
            STEP_SIZE,
            N_STEPS,
        )
        return position, position

    keys = jax.random.split(jax.random.key(SEED), N_DRAWS)
    _, draws = jax.lax.scan(body, jnp.ones(N_DIM), keys)
    return np.asarray(draws)[N_WARMUP:]


def main():
    draws = sample_chain()
    moved = np.any(draws[1:] != draws[:-1], axis=1)
    print(f"Mean of each dimension: {draws.mean(axis=0).round(2)}")
    print(f"Standard deviation of each dimension: {draws.std(axis=0).round(2)}")
    for q in [0.05, 0.95]:
        quantile = np.quantile(draws, q, axis=0).round(2)
        print(f"{q:.0%} quantile of each dimension: {quantile}")
    print(f"Share of steps that moved: {moved.mean():.2f}")


if __name__ == "__main__":
    main()
