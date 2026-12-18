# MCMC diagnostics

MCMC output can be wrong without looking wrong, so check diagnostics before using a fit.

- [Stan's guide to runtime warnings and convergence problems](https://mc-stan.org/learn-stan/diagnostics-warnings.html)

## Convergence: R-hat

- [Gelman–Rubin statistic](https://en.wikipedia.org/wiki/Gelman-Rubin_statistic)
- Aki Vehtari and others, [Rank-normalization, folding, and localization: an improved R-hat](https://arxiv.org/abs/1903.08008)
- [az.rhat](https://python.arviz.org/en/v0.21.0/api/generated/arviz.rhat.html)

## Effective sample size

- [Autocorrelation](https://en.wikipedia.org/wiki/Autocorrelation)
- [Effective sample size and Monte Carlo standard error in Stan](https://mc-stan.org/docs/reference-manual/analysis.html#effective-sample-size.section)
- [Bulk and tail ESS](https://mc-stan.org/learn-stan/diagnostics-warnings.html#bulk-and-tail-ess)
- [az.ess](https://python.arviz.org/en/v0.21.0/api/generated/arviz.ess.html) and [az.mcse](https://python.arviz.org/en/v0.21.0/api/generated/arviz.mcse.html)

## HMC-specific diagnostics

- [Divergent transitions](https://mc-stan.org/learn-stan/diagnostics-warnings.html#divergent-transitions-after-warmup)
- [Maximum tree depth](https://mc-stan.org/learn-stan/diagnostics-warnings.html#maximum-treedepth)
- [Low E-BFMI](https://mc-stan.org/learn-stan/diagnostics-warnings.html#bfmi-low)
- [az.bfmi](https://python.arviz.org/en/v0.21.0/api/generated/arviz.bfmi.html) and [az.plot_energy](https://python.arviz.org/en/v0.21.0/api/generated/arviz.plot_energy.html)

## Plots

- [az.plot_trace](https://python.arviz.org/en/v0.21.0/api/generated/arviz.plot_trace.html)
- [az.plot_rank](https://python.arviz.org/en/v0.21.0/api/generated/arviz.plot_rank.html)
- [az.plot_autocorr](https://python.arviz.org/en/v0.21.0/api/generated/arviz.plot_autocorr.html)
- [az.plot_pair](https://python.arviz.org/en/v0.21.0/api/generated/arviz.plot_pair.html): shows where divergences happen.

## Summaries

- [az.summary](https://python.arviz.org/en/v0.21.0/api/generated/arviz.summary.html)
