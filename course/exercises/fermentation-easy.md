# Exercise: fermentation model (easy mode)

## The model

In this exercise you will write the joint log density of a Bayesian statistical model of a batch fermentation. The model links measurements of biomass, substrate and product to five kinetic parameters through a system of ordinary differential equations with Monod kinetics. The module `src/course_exercises/monod.py` solves these equations for you, so you can concentrate on the statistical parts of the model.

Writing $y_{ts}$ for the measured amount of species $s$ at time $t$, $\hat{y}_{ts}(\theta)$ for the amount that the differential equations predict given kinetic parameters $\theta$, and $\theta_k$ for the $k$-th kinetic parameter, the model is:

$$
\begin{align*}
\ln y_{ts} &\sim N(\ln \hat{y}_{ts}(\theta), \sigma_y) \\
\ln \theta_k &\sim N(m_k, s_k)
\end{align*}
$$

The module `src/course_exercises/fermentation.py` sets $\sigma_y$ in the constant `SIGMA_Y`, and each $m_k$ and $s_k$ in the constants `PRIOR_LOC` and `PRIOR_SCALE`.

## Getting started

The module `src/course_exercises/fermentation.py` contains three unfinished functions, and `tests/test_fermentation.py` contains tests that check them. If you haven't already, install the course's dependencies:

```sh
uv sync
```

Then run the tests like this:

```sh
uv run pytest
```

## Tasks

1. Fill in `get_log_prior`, `get_log_likelihood` and `get_joint_log_density`, running the tests after each one. Each function's docstring describes what it should return.
2. When all the tests pass, fit the model to some simulated measurements:

   ```sh
   uv run python scripts/fit_fermentation.py
   ```

3. Look at the plot `results/fermentation/timecourses.png`. How well do the model's timecourses match the measurements and the true timecourses? The same folder also contains a posterior summary and some diagnostics, which we will look at more closely later in the course.
