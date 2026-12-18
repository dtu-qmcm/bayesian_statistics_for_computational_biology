"""Functions for exploring probability with Danlak's batch records.

JOINT gives the joint probability that a batch runs in each of Danlak's
bioreactors (rows, in the order of REACTORS) and ends in each outcome
(columns, in the order of OUTCOMES).

Fill in the functions below. After each one, run `uv run pytest` to check it.
"""

from jax import numpy as jnp
from jaxtyping import Array, Bool, Float

REACTORS = ["Agnes", "Hugo", "Old Reliable"]
OUTCOMES = ["fail", "success"]
JOINT: Float[Array, "3 2"] = jnp.array(
    [[0.02, 0.38], [0.03, 0.27], [0.12, 0.18]]
)


def check_event_space(sample_space: set, events: list[set]) -> bool:
    """Check whether some events form an event space.

    An event space must contain the whole sample space and be closed under
    complement and union.

    :param sample_space: Set of all possible outcomes.
    :param events: List of events, each a set of outcomes.
    :returns: True if the events form an event space, otherwise False.
    """
    raise NotImplementedError


def get_marginal(
    joint: Float[Array, "n_a n_b"],
    axis: int,
) -> Float[Array, " n"]:
    """Get the marginal distribution of one variable in a joint distribution.

    Example: get_marginal(JOINT, 0) gives the probability that a batch runs in
    each reactor, in the order of REACTORS.

    :param joint: Array of joint probabilities with shape (n_a, n_b).
    :param axis: Axis of the variable whose marginal distribution to return.
    :returns: Array of marginal probabilities, one per value of that variable.
    """
    raise NotImplementedError


def get_conditional(joint: Float[Array, "n_a n_b"]) -> Float[Array, "n_a n_b"]:
    """Get the distribution of the second variable given the first.

    Example: get_conditional(JOINT)[2] gives the probability of each outcome,
    in the order of OUTCOMES, for a batch that runs in Old Reliable.

    :param joint: Array of joint probabilities with shape (n_a, n_b).
    :returns: Array with shape (n_a, n_b) whose row i contains the conditional
        distribution of the second variable given that the first takes value i.
    """
    raise NotImplementedError


def get_reactor_given_failure(reactor: str) -> Float[Array, ""]:
    """Get the probability that a failed batch ran in a given reactor.

    Hint: use JOINT, REACTORS and OUTCOMES with the functions above.

    :param reactor: Name of one of the reactors in REACTORS.
    :returns: The probability, as a single number.
    """
    raise NotImplementedError

def check_independent(joint: Float[Array, "n_a n_b"]) -> Bool[Array, ""]:
    """Check whether the two variables in a joint distribution are independent.

    :param joint: Array of joint probabilities with shape (n_a, n_b).
    :returns: True if the variables are independent, up to rounding error.
    """
    raise NotImplementedError


def get_interval_probability(
    lower: float,
    upper: float,
    mu: float,
    sigma: float,
) -> Float[Array, ""]:
    """Get the probability that a normal random variable falls in an interval.

    Hint: a probability density is not a probability.

    :param lower: Lower end of the interval.
    :param upper: Upper end of the interval.
    :param mu: Location of the normal distribution.
    :param sigma: Scale of the normal distribution.
    :returns: The probability, as a single number.
    """
    raise NotImplementedError
