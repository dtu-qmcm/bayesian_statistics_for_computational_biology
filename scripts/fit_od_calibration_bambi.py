"""Fit the optical density calibration model with bambi."""

from pathlib import Path

import arviz as az
import bambi as bmb
import polars as pl

SEED = 1234
N_CHAIN = 4
N_WARMUP = 1000
N_SAMPLE = 1000
DATA_PATH = Path("data") / "od_calibration.csv"
OUTPUT_DIR = Path("results") / "od_calibration" / "bambi"
PRIORS = {
    "Intercept": bmb.Prior("Normal", mu=0.0, sigma=0.1),
    "concentration": bmb.Prior("Normal", mu=1.0, sigma=1.0),
    "sigma": bmb.Prior("HalfNormal", sigma=0.1),
}


def main() -> None:
    """Sample the posterior and save the results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pl.read_csv(DATA_PATH).to_pandas()
    model = bmb.Model(
        "od ~ concentration",
        data,
        priors=PRIORS,
        center_predictors=False,
    )
    print(model)
    idata = model.fit(
        draws=N_SAMPLE,
        tune=N_WARMUP,
        chains=N_CHAIN,
        cores=N_CHAIN,
        random_seed=SEED,
    )
    idata.to_netcdf(OUTPUT_DIR / "idata.nc")
    summary = az.summary(idata)
    summary.to_csv(OUTPUT_DIR / "summary.csv")
    n_divergent = int(idata.sample_stats["diverging"].sum())
    print(f"Divergent transitions: {n_divergent}")
    print(summary)


if __name__ == "__main__":
    main()
