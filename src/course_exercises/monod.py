"""Functions for simulating batch fermentations with Monod kinetics.

Arrays of amounts list biomass, substrate and product in that order.
"""

import equinox as eqx
from diffrax import ODETerm, PIDController, SaveAt, Tsit5, diffeqsolve
from jax import numpy as jnp
from jaxtyping import Array, Float, ScalarLike


class Parameters(eqx.Module):
    """Kinetic parameters of a batch fermentation on their natural scale.

    :param mu_max: Maximum specific growth rate (1/h).
    :param ks: Substrate concentration at half the maximum growth rate (g/L).
    :param production_rate: Product formed per unit of biomass growth (g/g).
    :param Y_xs: Biomass yield on substrate (g/g).
    :param Y_ps: Product yield on substrate (g/g).
    """

    mu_max: Float[Array, ""]
    ks: Float[Array, ""]
    production_rate: Float[Array, ""]
    Y_xs: Float[Array, ""]
    Y_ps: Float[Array, ""]


class LogParameters(eqx.Module):
    """Kinetic parameters of a batch fermentation on the log scale.

    Each field log_x holds the natural logarithm of the field x of Parameters.
    """

    log_mu_max: Float[Array, ""]
    log_ks: Float[Array, ""]
    log_production_rate: Float[Array, ""]
    log_Y_xs: Float[Array, ""]
    log_Y_ps: Float[Array, ""]


def exponentiate_parameters(log_parameters: LogParameters) -> Parameters:
    """Convert log-scale kinetic parameters to their natural scale.

    :param log_parameters: LogParameters object with the natural logarithm of
        each kinetic parameter.
    :returns: Parameters object with the kinetic parameters on their natural
        scale.
    """
    return Parameters(
        mu_max=jnp.exp(log_parameters.log_mu_max),
        ks=jnp.exp(log_parameters.log_ks),
        production_rate=jnp.exp(log_parameters.log_production_rate),
        Y_xs=jnp.exp(log_parameters.log_Y_xs),
        Y_ps=jnp.exp(log_parameters.log_Y_ps),
    )


def get_monod_rates(
    substrate_concentration: Float[Array, ""],
    parameters: Parameters,
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
    """Get the specific growth, production and substrate uptake rates.

    Growth follows Monod kinetics, production grows in proportion to growth,
    and uptake feeds both, with yields Y_xs and Y_ps.

    :param substrate_concentration: Substrate concentration (g/L).
    :param parameters: Parameters object with the kinetic parameters on their
        natural scale.
    :returns: Tuple of specific growth, production and uptake rates, each per
        unit of biomass (1/h).
    """
    growth = (parameters.mu_max * substrate_concentration) / (
        parameters.ks + substrate_concentration
    )
    production = parameters.production_rate * growth
    uptake = growth / parameters.Y_xs + production / parameters.Y_ps
    return growth, production, uptake


def get_monod_derivatives(
    t: ScalarLike,
    y: Float[Array, " 3"],
    args: tuple[Parameters, ScalarLike],
) -> Float[Array, " 3"]:
    """Get the rates of change of biomass, substrate and product amounts.

    The signature follows diffrax's convention for the function in an
    ODETerm, i.e. (t, y, args).

    :param t: Time (h), unused because the kinetics don't depend on time.
    :param y: Array of current amounts (g) with shape (3,).
    :param args: Tuple of a Parameters object and the fermenter volume (L).
    :returns: Array of rates of change (g/h) with shape (3,).
    """
    parameters, volume = args
    biomass, substrate, _ = y
    growth, production, uptake = get_monod_rates(substrate / volume, parameters)
    return jnp.array(
        [growth * biomass, -uptake * biomass, production * biomass],
    )


def get_expected_data(
    parameters: Parameters,
    y0: Float[Array, " 3"],
    timepoints: Float[Array, " n_timepoint"],
    volume: ScalarLike,
) -> Float[Array, "n_timepoint 3"]:
    """Simulate biomass, substrate and product amounts in a batch fermentation.

    If the solver fails, the returned array contains non-finite values instead
    of raising an error.

    :param parameters: Parameters object with the kinetic parameters on their
        natural scale.
    :param y0: Array of initial amounts (g) with shape (3,).
    :param timepoints: Array of times (h) with shape (n_timepoint,).
    :param volume: Fermenter volume (L).
    :returns: Array of amounts at each timepoint with shape (n_timepoint, 3).
    """
    solution = diffeqsolve(
        terms=ODETerm(get_monod_derivatives),
        solver=Tsit5(),
        t0=0.0,
        t1=timepoints[-1],
        dt0=0.01,
        y0=y0,
        args=(parameters, volume),
        saveat=SaveAt(ts=timepoints),
        stepsize_controller=PIDController(rtol=1e-5, atol=1e-7),
        throw=False,
    )
    return solution.ys
