"""A group's stderr must match how its score is aggregated."""

import math

import numpy as np
import pytest

import lmms_eval.api.metrics as metrics
from lmms_eval.api.group import ConfigurableGroup
from lmms_eval.api.metrics import mean, mean_stderr, pooled_sample_stderr
from lmms_eval.evaluator_utils import consolidate_group_results, consolidate_results

from .test_task_output_sample_len import _MeanTask, _task_output

SIZES = [100, 2000]
ACCURACIES = [0.5, 0.8]


def _subtask_scores(seed=0):
    rng = np.random.default_rng(seed)
    return [(rng.random(n) < p).astype(float).tolist() for n, p in zip(SIZES, ACCURACIES)]


def _group_results(scores, aggregation="mean", weight_by_size=False):
    names = [f"t{i}" for i in range(len(scores))]
    eval_tasks = [_task_output(name, [{"exact_match": x} for x in s]) for name, s in zip(names, scores)]
    results, _, _, versions, _, _ = consolidate_results(eval_tasks)
    group = ConfigurableGroup(
        config={
            "group": "g",
            "task": names,
            "aggregate_metric_list": [{"metric": "exact_match", "aggregation": aggregation, "filter_list": ["none"], "weight_by_size": weight_by_size}],
            "metadata": {"version": 1},
        }
    )
    results, _, _, _ = consolidate_group_results(results, versions, {group: {name: _MeanTask(name) for name in names}})
    return results["g"]


def test_unweighted_group_stderr_is_the_stderr_of_the_unweighted_mean():
    scores = _subtask_scores()
    group = _group_results(scores)
    stderrs = [mean_stderr(s) for s in scores]

    assert group["exact_match,none"] == pytest.approx(np.mean([mean(s) for s in scores]))
    # Var((m1 + ... + mk) / k) = (se1^2 + ... + sek^2) / k^2 for independent subtasks
    assert group["exact_match_stderr,none"] == pytest.approx(math.sqrt(sum(se**2 for se in stderrs)) / len(stderrs))
    assert group["exact_match_stderr,none"] > 2 * pooled_sample_stderr(stderrs, SIZES)


def test_unweighted_group_stderr_matches_a_stratified_bootstrap():
    scores = [np.array(s) for s in _subtask_scores(seed=1)]
    group = _group_results([s.tolist() for s in scores])

    rng = np.random.default_rng(0)
    draws = [np.mean([s[rng.integers(0, len(s), len(s))].mean() for s in scores]) for _ in range(4000)]
    assert group["exact_match_stderr,none"] == pytest.approx(np.std(draws, ddof=1), rel=0.05)


def test_size_weighted_group_keeps_the_pooled_stderr():
    scores = _subtask_scores()
    group = _group_results(scores, weight_by_size=True)
    assert group["exact_match_stderr,none"] == pytest.approx(pooled_sample_stderr([mean_stderr(s) for s in scores], SIZES))


def test_group_with_a_custom_aggregation_has_no_stderr():
    def best_subtask(scores, sizes, weight_by_size):
        return max(scores)

    group = _group_results(_subtask_scores(), aggregation=best_subtask)
    assert group["exact_match,none"] == pytest.approx(0.8, abs=0.05)
    assert group["exact_match_stderr,none"] == "N/A"


@pytest.mark.parametrize("iters", [999, 1000, 1500, 2500])
def test_bootstrap_stderr_draws_the_requested_number_of_resamples(monkeypatch, iters):
    monkeypatch.setattr(metrics, "sample_stddev", len)
    assert metrics.bootstrap_stderr(mean, [0.0, 1.0, 1.0], iters=iters) == iters
