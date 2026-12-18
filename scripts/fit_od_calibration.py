"""Fit the optical density calibration model with hand-written JAX code.

Run this script after completing the functions in
course_exercises.od_calibration. It samples the posterior with one MCMC chain
per CPU core, then saves the draws, diagnostics and a posterior summary in
OUTPUT_DIR.
"""

import os

N_CHAIN = 4
os.environ["XLA_FLAGS"] = (
    f"--xla_force_host_platform_device_count={N_CHAIN} "
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)

import logging
import time
from pathlib import Path

import arviz as az
import jax
import numpy as np
import polars as pl
from jax import numpy as jnp
from jaxtyping import Array, Float, Scalar
from teddys_blackjax_utils import patch_for_shard_map, run_nuts

from course_exercises import od_calibration

SEED = 1234
N_WARMUP = 1000
N_SAMPLE = 1000
INIT_PARAMS = {
    "intercept": jnp.array(0.0),
    "slope": jnp.array(1.0),
    "log_sigma": jnp.log(0.1),
}
INIT_SD = 0.1
DATA_PATH = Path("data") / "od_calibration.csv"
OUTPUT_DIR = Path("results") / "od_calibration" / "jax"
logger = logging.getLogger(__name__)


def get_log_density(
    params: dict[str, Scalar],
    od: Float[Array, " n"],
    concentration: Float[Array, " n"],
) -> Scalar:
    """Get the log posterior density on the unconstrained scale.

    :param params: Dict with keys intercept, slope and log_sigma.
    :param od: Measured optical density of each sample.
    :param concentration: Known concentration of each sample.
    :returns: The log posterior density of intercept, slope and log_sigma.
    """
    return (
        od_calibration.get_log_posterior(
            od,
            concentration,
            params["intercept"],
            params["slope"],
            jnp.exp(params["log_sigma"]),
        )
        + params["log_sigma"]
    )


def main() -> None:
    """Sample the posterior and save the results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(OUTPUT_DIR / "progress.log", mode="w"),
        ],
    )
    patch_for_shard_map()
    data = pl.read_csv(DATA_PATH)
    od = jnp.asarray(data["od"].to_numpy())
    concentration = jnp.asarray(data["concentration"].to_numpy())
    logger.info(
        f"Sampling {N_CHAIN} chains, {N_WARMUP} warmup and {N_SAMPLE} draws",
    )
    start = time.time()
    states, info = run_nuts(
        jax.random.key(SEED),
        lambda params: get_log_density(params, od, concentration),
        init_params=INIT_PARAMS,
        init_sd=INIT_SD,
        n_chain=N_CHAIN,
        n_warmup=N_WARMUP,
        n_sample=N_SAMPLE,
    )
    logger.info(f"Finished sampling in {time.time() - start:.0f}s")
    position = states.position
    idata = az.from_dict(
        posterior={
            "intercept": position["intercept"],
            "slope": position["slope"],
            "sigma": jnp.exp(position["log_sigma"]),
        },
        sample_stats={
            "diverging": info.is_divergent,
            "acceptance_rate": info.acceptance_rate,
            "n_steps": info.num_integration_steps,
        },
    )
    idata.to_netcdf(OUTPUT_DIR / "idata.nc")
    summary = az.summary(idata)
    summary.to_csv(OUTPUT_DIR / "summary.csv")
    n_divergent = int(np.sum(info.is_divergent))
    max_rhat = float(summary["r_hat"].max())
    passed = n_divergent == 0 and max_rhat < 1.01
    logger.info(
        f"Divergent transitions: {n_divergent}, max R-hat: {max_rhat:.3f}, "
        f"diagnostics {'passed' if passed else 'FAILED'}",
    )
    print(summary)
    logger.info(f"Saved results in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
