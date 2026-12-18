import arviz as az
import jax


def get_idata(states, info, coords=None, dims=None):
    idata = az.convert_to_inference_data(
        states.position,
        group="posterior",
        coords=coords,
        dims=dims,
    )
    sample_stats = {
        k: v for k, v in info._asdict().items() if isinstance(v, jax.Array)
    }
    idata.add_groups({"sample_stats": sample_stats})
    return idata
