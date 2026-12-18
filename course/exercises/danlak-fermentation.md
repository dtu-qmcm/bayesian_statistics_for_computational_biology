# Meeting 2: Bayesian fermentation model?

![](../img/danlak-logo.svg){fig-alt="Danlak logo: a black salmiak diamond with a budding yeast cell, and the slogan 'Liquorice, but make it biotech.'" width="60%"}

See [the role play guide](role-play.md) for how the session works.

## Danlak, six months later

The committee funded the postdoc. Six months on, the postdoc has built a Bayesian model of Bob's batches: an ordinary differential equation with Monod kinetics, embedded in a statistical model and fitted by MCMC to the data from `FINAL_v7_USE_THIS_ONE.xlsx`.

The results look interesting. The model says that Bob's maximum growth rate barely varies between batches, but the substrate affinity does, and it puts Old Reliable's batches in a group of their own. Every estimate comes with an uncertainty interval, some of them wide.

The fit takes about four hours on the postdoc's laptop. In a few runs the ODE solver failed for some parameter values, and the postdoc fixed this by changing the priors. The postdoc's contract ends next month.

## The decision

The project lead asks for DKK 400,000 for a second phase that would turn the model into a tool for planning the scale-up. The committee must decide whether to fund the second phase and, if so, which kind of model to keep:

- the custom JAX model with the embedded ODE, as it stands;
- a simpler regression of yield on batch conditions, which fits in seconds but knows nothing about Monod kinetics;
- a commercial bioprocess modelling tool with an annual licence and a support contract.

The software engineer will maintain whatever the committee chooses after the postdoc leaves.

## Role cards

Click on your role to open its card.

::: {.callout-note collapse="true"}
## Project lead

You supervised the postdoc and believe in the model.

- **You want:** the committee to fund the second phase with the ODE model.
- **You worry:** that the solver failures will be all anyone remembers.
:::

::: {.callout-note collapse="true"}
## Chair (CEO)

- **You want:** to tell the petrol station chain that the scale-up is under control.
- **You worry:** that you approved DKK 600,000 for a set of intervals.
:::

::: {.callout-note collapse="true"}
## Accountant

- **You want:** to know what the first phase earned before paying for a second.
- **You worry:** that a licence fee never goes away.
:::

::: {.callout-note collapse="true"}
## Marketing officer

- **You want:** something from the model for the packaging, such as "scientifically modelled flavour".
- **You worry:** that every number on the slides comes with a range.
:::

::: {.callout-note collapse="true"}
## Lab scientist

- **You want:** the model to explain why some batches fail.
- **You worry:** that the model separates Old Reliable's batches from the rest, just as you said all along, but also flags two of your own batches as odd.
- **Secret:** you know that those two batches used a different substrate delivery.
:::

::: {.callout-note collapse="true"}
## Software engineer

- **You want:** code with tests and documentation that runs on something other than the postdoc's laptop.
- **You worry:** that nobody else at Danlak can debug an ODE solver inside an MCMC sampler.
:::

::: {.callout-note collapse="true"}
## Quality assurance

- **You want:** to know what happens to a prediction when the ODE solver fails.
- **You worry:** that changing the priors until the solver stops failing will look bad to an auditor.
:::

::: {.callout-note collapse="true"}
## Investor (optional)

- **You want:** to know whether the model makes Danlak worth more.
- **You worry:** that four hours per fit will not scale to forty bioreactors.
:::
