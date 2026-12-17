from dataclasses import dataclass

import equinox as eqx
from diffrax import Dopri5, ODETerm, SaveAt, diffeqsolve
from jax import numpy as jnp
from jaxtyping import Array, Float, ScalarLike

from jax.scipy.stats import norm

Y0: Float[Array, "3"] = jnp.array([0.01, 0.5, 0.0])
#TIMEPOINTS: Float[Array, "n_timepoint"] = jnp.array([0.01, 0.05, 0.5, 0.8, 1.5])
TIMEPOINTS: Float[Array, "n_timepoint"] = jnp.linspace(0.01, 8.0, 10)
VOLUME: ScalarLike = 2.0
SIGMA_Y: ScalarLike = 0.2


class Parameters(eqx.Module):
    mu_max: ScalarLike
    ks: ScalarLike
    production_rate: ScalarLike
    Y_xs: ScalarLike
    Y_ps: ScalarLike


@dataclass
class Data:
    y: Float[Array, "n_timepoint 3"]


def monod_kinetics(
    S: ScalarLike, parameters: Parameters
) -> tuple[ScalarLike, ScalarLike, ScalarLike]:
    mu = (parameters.mu_max * S) / (parameters.ks + S)
    pi = parameters.production_rate * mu
    sigma = mu / parameters.Y_xs + pi / parameters.Y_ps
    return mu, pi, sigma


@ODETerm
def monod_vector_field(t, y, args):
    biomass, substrate, _ = y
    substrate_concentration = substrate / VOLUME
    params = args
    mu, pi, sigma = monod_kinetics(substrate_concentration, params)
    return jnp.array(
        [
            mu * biomass,
            -sigma * biomass,
            pi * biomass,
        ]
    )


def get_expected_data(parameters: Parameters) -> Data:
    solver = Dopri5()
    t1 = TIMEPOINTS[-1]
    solution = diffeqsolve(
        terms=monod_vector_field,
        t0=0,
        t1=t1,
        solver=solver,
        dt0=0.01,
        y0=Y0,
        saveat=SaveAt(ts=TIMEPOINTS),
        args=parameters,
    )
    return Data(y=solution.ys)


def get_log_prior(parameters: Parameters) -> ScalarLike:
    lprior_mu_max = norm.logpdf(jnp.log(parameters.mu_max),loc=jnp.log(1.5), scale=0.1)- jnp.log(parameters.mu_max) 
    lprior_ks = norm.logpdf(jnp.log(parameters.ks),loc=jnp.log(0.25), scale=0.5) - jnp.log(parameters.ks) 
    lprior_production_rate = norm.logpdf(jnp.log(parameters.production_rate),loc=jnp.log(0.3), scale=1) - jnp.log(parameters.production_rate) 
    lprior_Y_xs = norm.logpdf(jnp.log(parameters.Y_xs),loc=jnp.log(0.5), scale=0.5) - jnp.log(parameters.Y_xs) 
    lprior_Y_ps = norm.logpdf(jnp.log(parameters.Y_ps),loc=jnp.log(0.8), scale=0.2) - jnp.log(parameters.Y_ps) 
    lprior = lprior_mu_max+lprior_ks+lprior_production_rate+lprior_Y_xs+lprior_Y_ps
    return lprior


def get_log_likelihood(observed_data: Data, expected_data: Data) -> ScalarLike:
    log_lik = norm.logpdf(jnp.log(observed_data.y), loc=jnp.log(expected_data.y), scale=SIGMA_Y)
    return log_lik.sum()


def joint_log_density(parameters: Parameters, observed_data: Data) -> ScalarLike:
    expected_data = get_expected_data(parameters)
    log_prior = get_log_prior(parameters)
    log_likelihood = get_log_likelihood(observed_data, expected_data)
    return log_prior + log_likelihood


if __name__ == "__main__":
    from matplotlib import pyplot as plt

    example_params = Parameters(
        mu_max=1.5,
        ks=0.25,
        production_rate=0.3,
        Y_xs=0.5,
        Y_ps=0.8,
    )
    example_simulated_data = get_expected_data(example_params)
    plt.plot(TIMEPOINTS, example_simulated_data.y, label=["Biomass", "Substrate", "Product"])
    plt.xlabel("Time (h)")
    plt.ylabel("Amount (g)")
    plt.legend()
    plt.show()
