"""CLT and clustered stderrs must be on the scale of the aggregate they are reported next to."""

from types import SimpleNamespace

import numpy as np
import pytest

from lmms_eval.api.metrics import clustered_stderr, mean, mean_stderr
from lmms_eval.evaluator_utils import TaskOutput, consolidate_results
from lmms_eval.tasks.videomme.utils import videomme_aggregate_results

N_VIDEOS = 120
QUESTIONS_PER_VIDEO = 3


def _videomme_items(seed=0):
    """Per-question dicts as videomme_process_results returns them: 3 questions per video, correlated within a video."""
    rng = np.random.default_rng(seed)
    items = []
    for video in range(N_VIDEOS):
        skill = rng.normal(0.4, 1.0)
        for question in range(QUESTIONS_PER_VIDEO):
            correct = rng.random() < 1 / (1 + np.exp(-skill))
            items.append(
                {
                    "question_id": f"{video:03d}-{question}",
                    "duration": "short",
                    "category": "Knowledge",
                    "sub_category": "Humanity & History",
                    "task_category": "Temporal Perception",
                    "pred_answer": "A" if correct else "B",
                    "answer": "A",
                    "score": 1.0 if correct else 0.0,
                    "videoID": f"video_{video:03d}",
                }
            )
    return items


def _task_output(aggregation, items, task_config=None):
    task = SimpleNamespace(aggregation=lambda: {"score": aggregation}, higher_is_better=lambda: {"score": True}, args=None)
    output = TaskOutput(task=task, task_name="t", task_config=task_config or {})
    output.sample_metrics[("score", "none")].extend(items)
    output.sample_len = len(items)
    output.calculate_aggregate_metric(bootstrap_iters=100)
    output.calculate_clt_aggregate_metric()
    return output


def test_percent_aggregate_gets_percent_stderrs():
    items = _videomme_items()
    output = _task_output(videomme_aggregate_results, items, task_config={"cluster_key": "videoID"})
    scores = [x["score"] for x in items]
    videos = [x["videoID"] for x in items]

    assert output.agg_metrics["score,none"] == pytest.approx(100 * np.mean(scores))
    # SE(100 * mean) = 100 * SE(mean)
    assert output.agg_metrics["score_stderr_clt,none"] == pytest.approx(100 * np.std(scores, ddof=1) / np.sqrt(len(scores)))
    assert output.agg_metrics["score_stderr_clustered,none"] == pytest.approx(100 * clustered_stderr(scores, videos))


def test_percent_clustered_stderr_matches_cluster_bootstrap_of_the_reported_score():
    items = _videomme_items(seed=1)
    output = _task_output(videomme_aggregate_results, items, task_config={"cluster_key": "videoID"})

    # The reported score is 100 * correct / answered (checked above), so resample whole videos and recompute it.
    correct_by_video = np.array([x["score"] for x in items]).reshape(N_VIDEOS, QUESTIONS_PER_VIDEO)
    rng = np.random.default_rng(0)
    draws = [100 * correct_by_video[rng.integers(0, N_VIDEOS, N_VIDEOS)].mean() for _ in range(4000)]

    assert output.agg_metrics["score_stderr_clustered,none"] == pytest.approx(np.std(draws, ddof=1), rel=0.1)


def test_rounded_percent_aggregate_is_still_scaled():
    items = [{"score": float(i % 3 == 0)} for i in range(300)]

    def rounded_percent(results):
        return round(100 * sum(x["score"] for x in results) / len(results), 1)

    output = _task_output(rounded_percent, items)
    scores = [x["score"] for x in items]
    assert output.agg_metrics["score_stderr_clt,none"] == pytest.approx(100 * np.std(scores, ddof=1) / np.sqrt(len(scores)))


def test_mean_aggregate_keeps_the_unscaled_stderr():
    scores = [float(i % 4 == 0) for i in range(200)]
    output = _task_output(mean, scores)
    assert output.agg_metrics["score_stderr_clt,none"] == pytest.approx(mean_stderr(scores))
    assert output.agg_metrics["score_stderr_clustered,none"] == "N/A"


def test_aggregate_that_is_not_a_mean_of_the_scores_has_no_clt_stderr():
    items = [{"score": float(i % 3 == 0), "videoID": i // 3} for i in range(300)]

    def positive_f1(results):
        return 2 / 3  # stands in for a corpus statistic that is not mean(score)

    output = _task_output(positive_f1, items, task_config={"cluster_key": "videoID"})
    assert output.agg_metrics["score_stderr_clt,none"] == "N/A"
    assert output.agg_metrics["score_stderr_clustered,none"] == "N/A"


def test_results_table_shows_percent_stderr():
    items = _videomme_items()
    output = _task_output(videomme_aggregate_results, items, task_config={"cluster_key": "videoID"})
    results, *_ = consolidate_results([output])
    assert results["t"]["score_stderr_clt,none"] > 1.0
    assert results["t"]["score_stderr_clustered,none"] > results["t"]["score_stderr_clt,none"]
