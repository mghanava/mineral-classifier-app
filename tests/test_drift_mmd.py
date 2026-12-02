"""Verify the RBF MMD² statistic and its production permutation routing."""

import json
import math
from itertools import combinations
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from src.utilities.drift_detection_utils import AnalyzeDrift

GAMMA = 0.5
TOLERANCE = 1e-12
CONSTANT = (1, 1, 1, 1)
DUPLICATES = (0, 0, 3, 3)
REORDERED = (3, 0, 0, 3)
SEPARATED_DUPLICATES = ((0, 0, 0, 0), (3, 3, 3, 3))
DISTINCT_SEPARATED = ((0, 1, 2, 3), (4, 5, 6, 7))


def _reference(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    def kernel_mean(first: tuple[int, ...], second: tuple[int, ...]) -> float:
        return math.fsum(
            math.exp(-GAMMA * (x - y) ** 2) for x in first for y in second
        ) / (len(first) * len(second))

    return (
        kernel_mean(left, left)
        + kernel_mean(right, right)
        - 2 * kernel_mean(left, right)
    )


def _analyzer(left: tuple[int, ...], right: tuple[int, ...]) -> AnalyzeDrift:
    groups = [
        torch.tensor(group, dtype=torch.float64)[:, None] for group in (left, right)
    ]
    return AnalyzeDrift(
        *(Data(x=group, unscaled_features=group) for group in groups),
        gamma=GAMMA,
        seed=42,
        n_permutations=70,
        early_stopping_config={"enabled": False},
    )


def _save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("left", "right", "known"),
    [
        pytest.param(CONSTANT, CONSTANT, 0.0, id="constant"),
        pytest.param(DUPLICATES, DUPLICATES, 0.0, id="duplicates"),
        pytest.param(DUPLICATES, REORDERED, 0.0, id="reordered-incoming"),
        pytest.param(REORDERED, DUPLICATES, 0.0, id="reordered-reference"),
        pytest.param(
            *SEPARATED_DUPLICATES, 1.9777820069235155, id="separated-duplicates"
        ),
        pytest.param(*DISTINCT_SEPARATED, 0.911357725943021, id="distinct-separated"),
        pytest.param((0, 1, 3), (1, 2, 3, 5), None, id="unequal"),
        pytest.param((0,), (0, 3), None, id="singleton"),
    ],
)
def test_mmd_v_statistic_matches_scalar_reference(
    left: tuple[int, ...], right: tuple[int, ...], known: float | None, tmp_path: Path
) -> None:
    """Include self-pairs and all cross-pairs for either orientation of the groups."""
    analyzer = _analyzer(left, right)
    expected = _reference(left, right)
    observed = analyzer._mmd_v_statistic(analyzer.X1, analyzer.X2)
    swapped = analyzer._mmd_v_statistic(analyzer.X2, analyzer.X1)
    _save(
        tmp_path / "statistic.json",
        {
            "left": left,
            "right": right,
            "observed": observed,
            "swapped": swapped,
            "expected": expected,
        },
    )
    if known is not None:
        assert expected == pytest.approx(known, abs=TOLERANCE, rel=TOLERANCE)
    assert (observed, swapped) == pytest.approx(
        (expected, expected), abs=TOLERANCE, rel=TOLERANCE
    )


@pytest.mark.parametrize(
    ("left", "right", "expected_tail"),
    [
        pytest.param(CONSTANT, CONSTANT, 70, id="constant"),
        pytest.param(*SEPARATED_DUPLICATES, 2, id="separated-duplicates"),
        pytest.param(*DISTINCT_SEPARATED, 2, id="distinct-separated"),
    ],
)
def test_mmd_exhaustive_permutation_tail(
    left: tuple[int, ...],
    right: tuple[int, ...],
    expected_tail: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Supply positional allocations and record values through the production loop."""
    analyzer = _analyzer(left, right)
    pooled = left + right
    ids = tuple(range(len(pooled)))
    orders = [
        group + tuple(index for index in ids if index not in group)
        for group in combinations(ids, len(left))
    ]
    assert len(orders) == len(set(orders)) == 70
    assert orders[0] == ids
    assert orders[-1] == ids[4:] + ids[:4]
    draws = []
    statistics = []
    original = analyzer._mmd_v_statistic

    def prescribe(
        size: int, *, device: torch.device, generator: torch.Generator
    ) -> torch.Tensor:
        assert size == len(ids)
        order = orders[len(draws)]
        draws.append(order)
        return torch.tensor(order, dtype=torch.int64, device=device)

    def record(first: torch.Tensor, second: torch.Tensor) -> float:
        statistic = original(first, second)
        statistics.append(statistic)
        return statistic

    monkeypatch.setattr(torch, "randperm", prescribe)
    monkeypatch.setattr(analyzer, "_mmd_v_statistic", record)
    observed, p_value = analyzer._perform_permutation_test("mmd")
    reference_observed = _reference(left, right)
    reference_null = [
        _reference(
            tuple(pooled[index] for index in order[:4]),
            tuple(pooled[index] for index in order[4:]),
        )
        for order in draws
    ]
    strict_tail = [
        index for index, value in enumerate(statistics[1:]) if value >= observed
    ]
    inclusive_tail = [
        index
        for index, value in enumerate(reference_null)
        if value >= reference_observed
        or math.isclose(value, reference_observed, abs_tol=TOLERANCE, rel_tol=TOLERANCE)
    ]
    _save(
        tmp_path / "permutations.json",
        {
            "left": left,
            "right": right,
            "draw_orders": draws,
            "observed": observed,
            "null": statistics[1:],
            "reference_observed": reference_observed,
            "reference_null": reference_null,
            "strict_tail_indices": strict_tail,
            "inclusive_tail_indices": inclusive_tail,
            "p_value": p_value,
        },
    )
    assert draws == orders
    assert len(statistics) == 71 and observed == statistics[0]
    assert statistics == pytest.approx(
        [reference_observed, *reference_null], abs=TOLERANCE, rel=TOLERANCE
    )
    assert len(inclusive_tail) == expected_tail
    assert strict_tail == inclusive_tail
    assert p_value == expected_tail / len(orders)
