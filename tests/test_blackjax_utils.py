import jax
import numpy as np
from jax import numpy as jnp

from blackjax_utils import get_idata, run_nuts
from blackjax_utils.nuts import get_init_params


def test_get_init_params_centres_on_base():
    base = {"a": jnp.full(1000, 5.0)}
    sd = {"a": jnp.full(1000, 0.1)}
    init = get_init_params(jax.random.key(0), base, sd)
    assert abs(float(init["a"].mean()) - 5.0) < 0.05


def test_get_init_params_without_sd_returns_base():
    base = {"a": jnp.array([5.0, -2.0])}
    init = get_init_params(jax.random.key(0), base, None)
    np.testing.assert_allclose(init["a"], base["a"])


def test_get_idata_saves_to_netcdf(tmp_path):
    def log_density(params):
        return jax.scipy.stats.norm.logpdf(params["x"]).sum()

    states, info = run_nuts(
        jax.random.key(0),
        log_density,
        {"x": jnp.zeros(2)},
        n_chain=2,
        n_warmup=20,
        n_sample=20,
    )
    idata = get_idata(states, info)
    idata.to_netcdf(tmp_path / "idata.nc")
    assert "is_divergent" in idata.sample_stats
