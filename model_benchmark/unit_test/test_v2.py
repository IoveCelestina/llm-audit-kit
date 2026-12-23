"""Regression contracts for evidence math, effort isolation and independent reference conditions."""

import pytest

from model_benchmark import effort
from model_benchmark import planning
from model_benchmark import settings
from model_benchmark.unit_test import test_workbench


@pytest.mark.parametrize(
    "wins,losses,expected", [(0, 0, 1), (1, 1, 2 / 3), (0, 3, 1 / 4), (6, 0, 127 / 7), (7, 0, 255 / 8)]
)
def test_uniform_mixture_matches_integral(wins, losses, expected):
    assert effort.evidence(wins, losses) == pytest.approx(expected)


@pytest.mark.parametrize(
    "protocol,parameters,expected",
    [
        ("chat", {"thinking": {"type": "enabled"}}, {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}),
        ("responses", {"reasoning": {"summary": "auto"}}, {"reasoning": {"effort": "high", "summary": "auto"}}),
        ("anthropic", {}, {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}),
    ],
)
def test_effort_only_changes_protocol_specific_fields(protocol, parameters, expected):
    target = test_workbench.target(protocol).model_copy(update={"parameters": parameters})
    before = target.model_dump()
    assert effort.with_effort(target, "high").parameters == expected
    assert target.model_dump() == before


def test_reference_batches_require_matching_conditions_but_allow_another_endpoint():
    config = settings.Settings()
    source = test_workbench.target().model_copy(update={"claim": "exact-snapshot"})
    other = source.model_copy(update={"model": "alias", "base_url": "https://another.invalid"})
    key = planning.reference_key(source, "numeric", config)
    assert key == planning.reference_key(other, "numeric", config)
    for change in [{"protocol": "anthropic"}, {"parameters": {"reasoning_effort": "low"}}, {"claim": "other"}]:
        assert key != planning.reference_key(other.model_copy(update=change), "numeric", config)


def test_same_arm_comparison_requires_explicit_control():
    target = test_workbench.target().model_dump()
    target.update(effort="compare", high="low")
    with pytest.raises(ValueError, match="高档"):
        settings.validate_settings({"targets": [target], "suites": ["swap"]})
