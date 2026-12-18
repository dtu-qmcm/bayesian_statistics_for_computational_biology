# Model evaluation

A fit that passes diagnostics can still come from a bad model.

- Andrew Gelman and others, [Bayesian Workflow](https://arxiv.org/abs/2011.01808)

## Predictive checks

- [Prior and posterior predictive distributions](https://en.wikipedia.org/wiki/Posterior_predictive_distribution)
- [Prior predictive checks](https://mc-stan.org/docs/stan-users-guide/prior-predictive-checks.html) and [posterior predictive checks](https://mc-stan.org/docs/stan-users-guide/posterior-predictive-checks.html) in the Stan User's Guide
- Jonah Gabry and others, [Visualization in Bayesian workflow](https://arxiv.org/abs/1709.01449)
- [az.plot_ppc](https://python.arviz.org/en/v0.21.0/api/generated/arviz.plot_ppc.html) and [az.plot_bpv](https://python.arviz.org/en/v0.21.0/api/generated/arviz.plot_bpv.html)

## Scoring predictions

- [Scoring rule](https://en.wikipedia.org/wiki/Scoring_rule)
- [Cross-validation](https://en.wikipedia.org/wiki/Cross-validation_(statistics))

## Leave-one-out cross-validation

- Aki Vehtari, Andrew Gelman and Jonah Gabry, [Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC](https://arxiv.org/abs/1507.04544): introduces PSIS-LOO and ELPD.
- [Pareto smoothed importance sampling](https://arxiv.org/abs/1507.02646) and the [generalized Pareto distribution](https://en.wikipedia.org/wiki/Generalized_Pareto_distribution)
- [Cross-validation FAQ](https://mc-stan.org/loo/articles/online-only/faq.html)
- [az.loo](https://python.arviz.org/en/v0.21.0/api/generated/arviz.loo.html) and [az.plot_khat](https://python.arviz.org/en/v0.21.0/api/generated/arviz.plot_khat.html)

## Model comparison

- [Model selection](https://en.wikipedia.org/wiki/Model_selection)
- [az.compare](https://python.arviz.org/en/v0.21.0/api/generated/arviz.compare.html) and [az.plot_compare](https://python.arviz.org/en/v0.21.0/api/generated/arviz.plot_compare.html)

## Calibration

- [Calibration (statistics)](https://en.wikipedia.org/wiki/Calibration_(statistics))
- [Probability integral transform](https://en.wikipedia.org/wiki/Probability_integral_transform) and [az.plot_loo_pit](https://python.arviz.org/en/v0.21.0/api/generated/arviz.plot_loo_pit.html)
- Sean Talts and others, [Validating Bayesian inference algorithms with simulation-based calibration](https://arxiv.org/abs/1804.06788)
- [Simulation-based calibration in the Stan User's Guide](https://mc-stan.org/docs/stan-users-guide/simulation-based-calibration.html)
