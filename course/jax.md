# JAX

We use JAX to write models whose gradients we can calculate quickly.

## Getting started

- [JAX quickstart](https://docs.jax.dev/en/latest/quickstart.html)
- [Key concepts](https://docs.jax.dev/en/latest/key-concepts.html)

## Arrays and jax.numpy

- [jax.Array and jax.numpy](https://docs.jax.dev/en/latest/jax.numpy.html)
- [Default dtypes and 64-bit precision](https://docs.jax.dev/en/latest/default_dtypes.html): set `jax_enable_x64` for float64.
- [jaxtyping](https://docs.kidger.site/jaxtyping/): type annotations for array shapes and dtypes.

## Pure functions

- [Pure function](https://en.wikipedia.org/wiki/Pure_function)
- [JAX sharp bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)

## Just-in-time compilation

- [Just-in-time compilation](https://en.wikipedia.org/wiki/Just-in-time_compilation)
- [jax.jit](https://docs.jax.dev/en/latest/jit-compilation.html)
- [Control flow and logical operators with JIT](https://docs.jax.dev/en/latest/control-flow.html)

## Automatic differentiation

- [Automatic differentiation](https://en.wikipedia.org/wiki/Automatic_differentiation)
- [jax.grad](https://docs.jax.dev/en/latest/automatic-differentiation.html)

## Automatic vectorisation

- [jax.vmap](https://docs.jax.dev/en/latest/automatic-vectorization.html)

## Random numbers

- [Pseudorandom numbers and PRNG keys](https://docs.jax.dev/en/latest/random-numbers.html)

## Pytrees

- [Working with pytrees](https://docs.jax.dev/en/latest/pytrees.html)
- [jax.tree.map](https://docs.jax.dev/en/latest/_autosummary/jax.tree.map.html)
- [Equinox](https://docs.kidger.site/equinox/): models as pytrees.

## Libraries built on JAX

- [Diffrax](https://docs.kidger.site/diffrax/): differential equation solvers.
- [BlackJAX](https://blackjax-devs.github.io/blackjax/): MCMC samplers.
- [Awesome JAX](https://github.com/n2cholas/awesome-jax)
