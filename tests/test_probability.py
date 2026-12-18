import pytest
from jax import numpy as jnp
from scipy.stats import norm

from course_exercises.probability import (
    JOINT,
    REACTORS,
    check_event_space,
    check_independent,
    get_conditional,
    get_interval_probability,
    get_marginal,
    get_reactor_given_failure,
)


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        ([set(), {0, 1}, {2, 3}, {0, 1, 2, 3}], True),
        ([set(), {0}, {1}, {2}, {3}, {0, 1, 2, 3}], False),
        ([set(), {0}, {1, 2, 3}, {0, 1, 2, 3}], True),
        ([{0}, {1, 2, 3}], False),
        ([], False),
        ([set(), {0}, {1, 2, 3}, {1}, {0, 2, 3}, {0, 1, 2, 3}], False),
    ],
)
def test_check_event_space(events, expected):
    assert check_event_space({0, 1, 2, 3}, events) == expected


def test_check_event_space_power_set():
    power_set = [{i for i in range(3) if (s >> i) & 1} for s in range(8)]
    assert check_event_space({0, 1, 2}, power_set)


def test_check_event_space_named_outcomes():
    sample_space = {"fail", "success"}
    assert check_event_space(
        sample_space,
        [set(), {"fail"}, {"success"}, sample_space],
    )
    assert not check_event_space(sample_space, [set(), {"fail"}, sample_space])


def test_get_marginal():
    assert get_marginal(JOINT, 0) == pytest.approx([0.4, 0.3, 0.3])
    assert get_marginal(JOINT, 1) == pytest.approx([0.17, 0.83])


def test_get_conditional():
    conditional = get_conditional(JOINT)
    assert conditional.sum(axis=1) == pytest.approx([1.0, 1.0, 1.0])
    assert conditional[2] == pytest.approx([0.4, 0.6])


def test_get_reactor_given_failure():
    result = get_reactor_given_failure("Old Reliable")
    assert float(result) == pytest.approx(0.12 / 0.17)
    total = sum(float(get_reactor_given_failure(r)) for r in REACTORS)
    assert total == pytest.approx(1.0)


def test_check_independent():
    assert not check_independent(JOINT)
    independent = jnp.outer(jnp.array([0.4, 0.3, 0.3]), jnp.array([0.2, 0.8]))
    assert check_independent(independent)


@pytest.mark.parametrize(
    ("lower", "upper", "mu", "sigma"),
    [(-1.0, 1.0, 0.0, 1.0), (0.5, 0.51, 0.5, 0.001), (2.0, 3.0, 1.0, 2.0)],
)
def test_get_interval_probability(lower, upper, mu, sigma):
    expected = norm.cdf(upper, mu, sigma) - norm.cdf(lower, mu, sigma)
    result = get_interval_probability(lower, upper, mu, sigma)
    assert float(result) == pytest.approx(expected, rel=1e-5)
    assert 0.0 <= float(result) <= 1.0
