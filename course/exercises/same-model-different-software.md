# Exercise: fit the same model with different software

## The model

In this exercise you will fit the optical density calibration model from [the earlier exercise](calibrate-the-od-meter.md) three times: once with your own JAX code, once with the formula-based package [bambi](https://bambinos.github.io/bambi/) and once with the probabilistic programming language [NumPyro](https://num.pyro.ai/). As a reminder, the model is:

$$
\begin{align*}
od_i &\sim N(\alpha + \beta \cdot c_i, \sigma) \\
\alpha &\sim N(0, 0.1) \\
\beta &\sim N(1, 1) \\
\sigma &\sim HN(0.1)
\end{align*}
$$

The file `data/od_calibration.csv` contains the measurements: one row per sample, with columns `concentration` and `od`.

All three programs describe the same model and use the same kind of sampler, so their posterior summaries should agree up to Monte Carlo error.

## Getting started

You need the functions in `src/course_exercises/od_calibration.py` from the earlier exercise. If you have not finished them, copy them from [the solutions branch](https://github.com/dtu-qmcm/bayesian_statistics_for_computational_biology/blob/solutions/src/course_exercises/od_calibration.py). See [how to do the code exercises](code-exercises.md) for how to set up your computer.

Write your bambi and NumPyro code in your own scripts, for example `scripts/fit_od_bambi.py` and `scripts/fit_od_numpyro.py`.

## Tasks

1. Fit the model with your JAX functions:

   ```sh
   uv run python scripts/fit_od_calibration.py
   ```

   The script prints a posterior summary and saves the draws in `results/od_calibration/jax`. Look at how the script handles the constraint that $\sigma$ must be positive.

2. Fit the model with bambi. The formula `"od ~ concentration"` gives the linear part of the model, and the `priors` argument of `bambi.Model` takes a dict that maps each parameter's name to a `bambi.Prior`, for example `bambi.Prior("Normal", mu=0, sigma=0.1)`. In bambi, $\alpha$ has the name `Intercept`, $\beta$ takes the name of its predictor, `concentration`, and $\sigma$ has the name `sigma`. Print the model to check that bambi uses the priors you intended.

   By default, bambi centres the predictors, so that its intercept prior applies to the expected optical density at the mean concentration rather than at zero concentration. Set `center_predictors=False` to match our model.

3. Fit the model with NumPyro. Write a model function that uses `numpyro.sample` once for each parameter and once, with the `obs` argument, for the measurements. Then sample with `numpyro.infer.MCMC` and `numpyro.infer.NUTS`, and convert the result with `arviz.from_numpyro`.

4. Use `arviz.summary` to compare the three posteriors. Check that each run has no divergent transitions and that every $\hat{R}$ is close to 1, then check that the means and standard deviations agree.

## Discussion

- What did each tool make easy, and what did it make hard? Think about writing the model, setting the priors, handling the constraint on $\sigma$ and getting diagnostics.
- Suppose you wanted to replace the straight line with the Monod model from the fermentation exercise. Which of the three tools would you choose, and why?
- What happens to the bambi results if you leave `center_predictors` at its default value? Why?
