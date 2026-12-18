# Exercise: fix a leapfrog integrator

## The sampler

Hamiltonian Monte Carlo treats the negative log density of the target distribution as a landscape and simulates a particle sliding over it. Writing $q$ for the particle's position, $p$ for its momentum and $\pi$ for the target density, the particle's total energy is:

$$
H(q, p) = -\ln \pi(q) + \frac{1}{2} p^\top p
$$

The sampler can't follow the particle exactly, so it approximates the particle's path with a sequence of leapfrog steps. Each leapfrog step with step size $\epsilon$ does three updates:

$$
\begin{align*}
p &\leftarrow p + \frac{\epsilon}{2} \nabla \ln \pi(q) \\
q &\leftarrow q + \epsilon p \\
p &\leftarrow p + \frac{\epsilon}{2} \nabla \ln \pi(q)
\end{align*}
$$

A good leapfrog integrator has two properties that make Hamiltonian Monte Carlo work:

- **Approximate energy conservation**: the total energy stays close to its starting value, even after many steps.
- **Reversibility**: if you take some steps, flip the sign of the momentum and take the same number of steps again, you get back to where you started.

## Getting started

The module `src/course_exercises/leapfrog.py` contains a function `take_leapfrog_step` that runs but contains two mistakes, and two unfinished functions. The file `tests/test_leapfrog.py` contains tests that check them. See [how to do the code exercises](code-exercises.md) for how to set up and run the tests.

Unlike in the other exercises, some tests fail before you change anything: these are the tests of `take_leapfrog_step`.

## Tasks

1. Fix `take_leapfrog_step`. The tests check that it matches the velocity Verlet integrator in the library blackjax, that it is reversible and that it conserves energy. Which tests does each of the two mistakes break, and why?
2. Fill in `get_hamiltonian` and `take_hmc_step`, running the tests after each one.
3. When all the tests pass, sample a standard normal distribution with your sampler:

   ```sh
   uv run python scripts/sample_with_hmc.py
   ```

4. Change `STEP_SIZE` and `N_STEPS` at the top of `scripts/sample_with_hmc.py` and run the script again. Try a step size of 2.5 with 3 steps, and a step size of 1.0 with 3 steps. What goes wrong in each case, and why?
