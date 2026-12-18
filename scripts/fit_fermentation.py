"""Fit the fermentation model to simulated measurements.

Run this script after completing the functions in course_exercises.fermentation.
It simulates measurements from known parameter values, samples the posterior
with one MCMC chain per CPU core, then saves the draws, diagnostics and a plot
of the timecourses in OUTPUT_DIR.
"""

import os

N_CHAIN = 4
os.environ["XLA_FLAGS"] = (
    f"--xla_force_host_platform_device_count={N_CHAIN} "
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
)

import time
from functools import partial
from pathlib import Path

import arviz as az
import jax
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from jax import numpy as jnp
from teddys_blackjax_utils import patch_for_shard_map, run_nuts

from course_exercises import fermentation
from course_exercises.monod import (
    LogParameters,
    exponentiate_parameters,
    get_expected_data,
)

SEED = 1234
N_WARMUP = 500
N_SAMPLE = 500
INIT_SD = 0.1
N_PLOT_DRAW = 200
N_PLOT_TIMEPOINT = 100
SPECIES = ["Biomass", "Substrate", "Product"]
COLOR = "#257de0"
BAND_COLOR = "#b6d5f8"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
OUTPUT_DIR = Path("results") / "fermentation"
TRUE_LOG_PARAMETERS = LogParameters(
    log_mu_max=jnp.log(1.5),
    log_ks=jnp.log(0.25),
    log_production_rate=jnp.log(0.3),
    log_Y_xs=jnp.log(0.5),
    log_Y_ps=jnp.log(0.8),
)


def log_progress(message: str, log_file: Path) -> None:
    """Print a timestamped message and append it to a log file.

    :param message: Message to record.
    :param log_file: Path of the log file.
    """
    line = f"{time.strftime('%H:%M:%S')} {message}"
    print(line, flush=True)
    with log_file.open("a") as f:
        f.write(line + "\n")


def simulate_measurements(
    key: jax.Array,
    log_parameters: LogParameters,
) -> jax.Array:
    """Simulate measurements with lognormal measurement error.

    :param key: JAX random key.
    :param log_parameters: LogParameters object with the natural logarithm of
        each kinetic parameter.
    :returns: Array of simulated measurements with shape (n_timepoint, 3).
    """
    expected = get_expected_data(
        exponentiate_parameters(log_parameters),
        fermentation.Y0,
        fermentation.TIMEPOINTS,
        fermentation.VOLUME,
    )
    noise = jax.random.normal(key, expected.shape) * fermentation.SIGMA_Y
    return expected * jnp.exp(noise)


def get_chain_diagnostics(idata: az.InferenceData) -> dict[str, np.ndarray]:
    """Get diagnostics for each MCMC chain separately.

    :param idata: InferenceData object with posterior and sample_stats groups.
    :returns: Dict mapping each diagnostic's name to an array with one value
        per chain.
    """
    stats = idata.sample_stats
    min_ess = [
        float(
            az.ess(idata.posterior.isel(chain=[c])).to_array().min().item(),
        )
        for c in range(idata.posterior.sizes["chain"])
    ]
    return {
        "chain": np.arange(idata.posterior.sizes["chain"]),
        "n_divergent": stats["diverging"].sum("draw").values,
        "mean_acceptance_rate": stats["acceptance_rate"].mean("draw").values,
        "mean_n_leapfrog": stats["n_steps"].mean("draw").values,
        "min_ess_bulk": np.array(min_ess),
    }


def get_timecourses(
    log_parameters: LogParameters,
    timepoints: jax.Array,
) -> jax.Array:
    """Simulate timecourses for a batch of parameter values.

    :param log_parameters: LogParameters object whose fields are arrays with
        shape (n_draw,).
    :param timepoints: Array of times (h) with shape (n_timepoint,).
    :returns: Array of amounts with shape (n_draw, n_timepoint, 3).
    """
    return jax.vmap(
        lambda p: get_expected_data(
            exponentiate_parameters(p),
            fermentation.Y0,
            timepoints,
            fermentation.VOLUME,
        ),
    )(log_parameters)


def plot_timecourses(
    posterior_log_parameters: LogParameters,
    observed: jax.Array,
    path: Path,
) -> None:
    """Plot posterior timecourses with the measurements and save the figure.

    Each panel shows one species: the posterior median and 90% interval of
    its expected amount, its true timecourse and its measurements.

    :param posterior_log_parameters: LogParameters object whose fields are
        arrays of posterior draws with shape (n_chain, n_draw).
    :param observed: Array of measurements with shape (n_timepoint, 3).
    :param path: Path to save the figure to.
    """
    flat = jax.tree.map(lambda x: x.reshape(-1), posterior_log_parameters)
    n_total = jax.tree.leaves(flat)[0].shape[0]
    keep = np.linspace(0, n_total - 1, N_PLOT_DRAW).astype(int)
    draws = jax.tree.map(lambda x: x[keep], flat)
    timepoints = jnp.linspace(
        0.01,
        float(fermentation.TIMEPOINTS[-1]),
        N_PLOT_TIMEPOINT,
    )
    timecourses = np.asarray(get_timecourses(draws, timepoints))
    true = np.asarray(
        get_timecourses(
            jax.tree.map(lambda x: x[None], TRUE_LOG_PARAMETERS),
            timepoints,
        )[0],
    )
    low, median, high = np.nanquantile(timecourses, [0.05, 0.5, 0.95], axis=0)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharex=True)
    for i, (ax, species) in enumerate(zip(axes, SPECIES, strict=True)):
        ax.fill_between(
            timepoints,
            low[:, i],
            high[:, i],
            color=BAND_COLOR,
            linewidth=0,
            label="Posterior 90% interval",
        )
        ax.plot(timepoints, median[:, i], color=COLOR, lw=2, label="Median")
        ax.plot(
            timepoints,
            true[:, i],
            color=MUTED_COLOR,
            lw=1,
            ls="--",
            label="True",
        )
        ax.scatter(
            fermentation.TIMEPOINTS,
            observed[:, i],
            s=20,
            color=TEXT_COLOR,
            zorder=3,
            label="Measurement",
        )
        ax.set_xlabel("Time (h)", color=TEXT_COLOR)
        ax.set_ylabel(f"{species} (g)", color=TEXT_COLOR)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED_COLOR)
    axes[1].legend(frameon=False, fontsize="small", loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Simulate measurements, sample the posterior and save the results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_file = OUTPUT_DIR / "progress.log"
    log_file.write_text("")
    patch_for_shard_map()
    simulation_key, sampling_key = jax.random.split(jax.random.key(SEED))
    observed = simulate_measurements(simulation_key, TRUE_LOG_PARAMETERS)
    np.savetxt(OUTPUT_DIR / "measurements.csv", observed, delimiter=",")
    log_progress(
        f"Simulated measurements with shape {observed.shape}",
        log_file,
    )
    log_posterior = partial(
        fermentation.get_joint_log_density,
        observed_measurements=observed,
    )
    log_progress(
        f"Sampling {N_CHAIN} chains, {N_WARMUP} warmup and {N_SAMPLE} draws",
        log_file,
    )
    start = time.time()
    states, info = run_nuts(
        sampling_key,
        log_posterior,
        init_params=fermentation.PRIOR_LOC,
        init_sd=INIT_SD,
        n_chain=N_CHAIN,
        n_warmup=N_WARMUP,
        n_sample=N_SAMPLE,
    )
    log_progress(f"Finished sampling in {time.time() - start:.0f}s", log_file)
    idata = az.from_dict(
        posterior=states.position.__dict__,
        sample_stats={
            "diverging": info.is_divergent,
            "acceptance_rate": info.acceptance_rate,
            "n_steps": info.num_integration_steps,
        },
    )
    idata.to_netcdf(OUTPUT_DIR / "idata.nc")
    chain_diagnostics = get_chain_diagnostics(idata)
    pd.DataFrame(chain_diagnostics).to_csv(
        OUTPUT_DIR / "chain_diagnostics.csv",
        index=False,
    )
    summary = az.summary(idata, kind="all")
    summary["true"] = [
        float(getattr(TRUE_LOG_PARAMETERS, name)) for name in summary.index
    ]
    summary.to_csv(OUTPUT_DIR / "summary.csv")
    n_divergent = int(chain_diagnostics["n_divergent"].sum())
    max_rhat = float(az.rhat(idata).to_array().max())
    passed = n_divergent == 0 and max_rhat < 1.01
    log_progress(
        f"Divergent transitions: {n_divergent}, max R-hat: {max_rhat:.3f}, "
        f"diagnostics {'passed' if passed else 'FAILED'}",
        log_file,
    )
    print(summary[["mean", "sd", "true", "ess_bulk", "r_hat"]])
    plot_timecourses(states.position, observed, OUTPUT_DIR / "timecourses.png")
    log_progress(f"Saved results in {OUTPUT_DIR}", log_file)


if __name__ == "__main__":
    main()
