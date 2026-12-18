# Markov chain Monte Carlo

Most Bayesian models in this course are fitted with Markov chain Monte Carlo (MCMC).

## Monte Carlo

- [Monte Carlo method](https://en.wikipedia.org/wiki/Monte_Carlo_method)
- [Monte Carlo integration](https://en.wikipedia.org/wiki/Monte_Carlo_integration): estimating an expectation from random draws.

## Markov chains

- [Markov chain](https://en.wikipedia.org/wiki/Markov_chain)
- [Stationary distribution](https://en.wikipedia.org/wiki/Discrete-time_Markov_chain#Stationary_distributions)
- [Detailed balance](https://en.wikipedia.org/wiki/Detailed_balance)
- [Markov chain Monte Carlo](https://en.wikipedia.org/wiki/Markov_chain_Monte_Carlo)

## Metropolis–Hastings

- [Metropolis–Hastings algorithm](https://en.wikipedia.org/wiki/Metropolis%E2%80%93Hastings_algorithm)
- [blackjax random walk samplers](https://blackjax-devs.github.io/blackjax/autoapi/blackjax/mcmc/random_walk/index.html)

## High dimensions

- [Curse of dimensionality](https://en.wikipedia.org/wiki/Curse_of_dimensionality)
- [Typical set](https://en.wikipedia.org/wiki/Typical_set)

## Hamiltonian Monte Carlo

- [Hamiltonian Monte Carlo](https://en.wikipedia.org/wiki/Hamiltonian_Monte_Carlo)
- [Leapfrog integration](https://en.wikipedia.org/wiki/Leapfrog_integration) and [symplectic integrators](https://en.wikipedia.org/wiki/Symplectic_integrator)
- [Mass matrix (metric)](https://mc-stan.org/docs/reference-manual/mcmc.html#the-euclidean-metric-aka-mass-matrix)
- Michael Betancourt, [A Conceptual Introduction to Hamiltonian Monte Carlo](https://arxiv.org/abs/1701.02434)
- [blackjax HMC](https://blackjax-devs.github.io/blackjax/autoapi/blackjax/mcmc/hmc/index.html)

## NUTS and adaptation

- Matthew Hoffman and Andrew Gelman, [The No-U-Turn Sampler](https://arxiv.org/abs/1111.4246)
- [Step size and mass matrix adaptation in Stan](https://mc-stan.org/docs/reference-manual/mcmc.html#hmc-algorithm-parameters)
- [blackjax NUTS](https://blackjax-devs.github.io/blackjax/autoapi/blackjax/mcmc/nuts/index.html) and [window adaptation](https://blackjax-devs.github.io/blackjax/autoapi/blackjax/adaptation/window_adaptation/index.html)

## Divergent transitions

- [Divergent transitions in Stan](https://mc-stan.org/docs/reference-manual/mcmc.html#divergent-transitions)
- Michael Betancourt, [Diagnosing biased inference with divergences](https://betanalpha.github.io/assets/case_studies/divergences_and_bias.html)
