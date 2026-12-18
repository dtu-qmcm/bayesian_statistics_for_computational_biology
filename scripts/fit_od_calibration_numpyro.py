"""Fit the optical density calibration model with NumPyro."""

from pathlib import Path

import arviz as az
import jax
import numpyro
import numpyro.distributions as dist
import polars as pl
from jaxtyping import Array, Float
from numpyro.infer import MCMC, NUTS

SEED = 1234
N_CHAIN = 4
N_WARMUP = 1000
N_SAMPLE = 1000
DATA_PATH = Path("data") / "od_calibration.csv"
OUTPUT_DIR = Path("results") / "od_calibration" / "numpyro"


def od_model(
    concentration: Float[Array, " n"],
    od: Float[Array, " n"] | None = None,
) -> None:
    """Describe the calibration model as a NumPyro model.

    :param concentration: Known concentration of each sample.
    :param od: Measured optical density of each sample, or None to simulate.
    """
    intercept = numpyro.sample("intercept", dist.Normal(0.0, 0.1))
    slope = numpyro.sample("slope", dist.Normal(1.0, 1.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.1))
    numpyro.sample(
        "od",
        dist.Normal(intercept + slope * concentration, sigma),
        obs=od,
    )


def main() -> None:
    """Sample the posterior and save the results."""
    numpyro.set_host_device_count(N_CHAIN)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pl.read_csv(DATA_PATH)
    mcmc = MCMC(
        NUTS(od_model),
        num_warmup=N_WARMUP,
        num_samples=N_SAMPLE,
        num_chains=N_CHAIN,
        chain_method="parallel",
    )
    mcmc.run(
        jax.random.key(SEED),
        concentration=data["concentration"].to_numpy(),
        od=data["od"].to_numpy(),
    )
    idata = az.from_numpyro(mcmc)
    idata.to_netcdf(OUTPUT_DIR / "idata.nc")
    summary = az.summary(idata)
    summary.to_csv(OUTPUT_DIR / "summary.csv")
    n_divergent = int(idata.sample_stats["diverging"].sum())
    print(f"Divergent transitions: {n_divergent}")
    print(summary)


if __name__ == "__main__":
    main()
