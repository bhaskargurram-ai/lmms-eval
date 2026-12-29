"""CLT and clustered stderr must be on the scale of the reported score.

VideoMME scores each question 0/1 but reports ``100 * accuracy``, so its stderr has to be
reported in percentage points as well.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lmms_eval.api.metrics import clustered_stderr
from lmms_eval.api.task import ConfigurableTask
from lmms_eval.evaluator_utils import TaskOutput, metric_score_keys
from lmms_eval.tasks.cgav_counting import utils as cgav_utils
from lmms_eval.tasks.longvideo_reason.utils import longvideo_reason_aggregate_format
from lmms_eval.tasks.osi_bench.utils import aggregate_overall as osi_aggregate_overall
from lmms_eval.tasks.videomme.utils import videomme_aggregate_results
from lmms_eval.utils import load_yaml_config


def _videomme_result(score: int, video: int) -> dict:
    answer = "A"
    return {
        "question_id": f"{video}-{score}",
        "duration": "short",
        "category": "Knowledge",
        "sub_category": "Humanity & History",
        "task_category": "Temporal Perception",
        "pred_answer": answer if score else "B",
        "answer": answer,
        "score": float(score),
        "videoID": f"v{video}",
    }


def _run(aggregate, items, cluster_key=None, **task_config):
    task = SimpleNamespace(aggregation=lambda: {"m": aggregate}, higher_is_better=lambda: {"m": True}, args=None)
    if cluster_key:
        task_config["cluster_key"] = cluster_key
    output = TaskOutput(task=task, task_name="t", task_config=task_config)
    output.sample_metrics[("m", "none")] = items
    output.sample_len = len(items)
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    return output.agg_metrics


def test_videomme_stderr_is_in_percentage_points():
    scores = [1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0]
    items = [_videomme_result(s, i // 3) for i, s in enumerate(scores)]
    metrics = _run(videomme_aggregate_results, items, cluster_key="videoID")

    se = np.std(scores, ddof=1) / math.sqrt(len(scores))
    assert metrics["m,none"] == pytest.approx(100 * np.mean(scores))
    assert metrics["m_stderr_clt,none"] == pytest.approx(100 * se)
    assert metrics["m_stderr_clustered,none"] == pytest.approx(100 * clustered_stderr(scores, [it["videoID"] for it in items]))


def test_mean_scale_stderr_is_unchanged():
    scores = [1.0, 0.0, 1.0, 1.0, 0.0]
    metrics = _run(lambda xs: sum(xs) / len(xs), scores)
    assert metrics["m_stderr_clt,none"] == pytest.approx(np.std(scores, ddof=1) / math.sqrt(len(scores)))


def test_rounded_percentage_stderr_is_in_percentage_points():
    # osi_bench reports round(100 * mean, 2): 7/24 -> 29.17, which is not exactly 100 * mean.
    scores = [1.0] * 7 + [0.0] * 17
    metrics = _run(osi_aggregate_overall, [{"score": s, "total": 1} for s in scores])

    assert metrics["m,none"] == pytest.approx(29.17)
    assert metrics["m_stderr_clt,none"] == pytest.approx(100 * np.std(scores, ddof=1) / math.sqrt(len(scores)))


def _shared_records(n=1000, n_correct=500):
    # The setup of #1972: one record per question, shared by every metric of the task.
    # 500 of 1000 answers are correct and 980 of 1000 replies are well formatted.
    return [{"problem_type": "goal", "wellformed": True, "video": f"v{i // 2}", "score": float(i < n_correct), "format_score": float(i % 50 != 0)} for i in range(n)]


def test_a_metric_score_key_reads_the_field_its_aggregator_averages():
    records = _shared_records()
    metrics = _run(longvideo_reason_aggregate_format, records, cluster_key="video", metric_list=[{"metric": "m", "score_key": "format_score"}])

    # Standard error of a proportion p = 0.98 with n = 1000, in percentage points:
    # 100 * sqrt(0.98 * 0.02 * 1000 / 999) / sqrt(1000) = 0.4429.
    assert metrics["m,none"] == pytest.approx(98.0)
    assert metrics["m_stderr_clt,none"] == pytest.approx(100 * math.sqrt(0.98 * 0.02 * 1000 / 999) / math.sqrt(1000))
    assert metrics["m_stderr_clt,none"] == pytest.approx(0.4429, abs=5e-5)
    formatted = [r["format_score"] for r in records]
    assert metrics["m_stderr_clustered,none"] == pytest.approx(100 * clustered_stderr(formatted, [r["video"] for r in records]))


def test_a_metric_without_its_own_score_key_uses_the_task_score_key():
    records = _shared_records()
    other_metric = [{"metric": "other", "score_key": "format_score"}]

    # sd of 500 ones and 500 zeros is sqrt(0.25 * 1000 / 999); the format aggregator reports 98.0,
    # which is not 100 * mean(score), so this value stays on the 0-1 scale as before.
    default = _run(longvideo_reason_aggregate_format, records, metric_list=other_metric)
    assert default["m_stderr_clt,none"] == pytest.approx(math.sqrt(0.25 / 999))

    task_level = _run(longvideo_reason_aggregate_format, records, score_key="format_score", metric_list=[{"metric": "m"}])
    assert task_level["m_stderr_clt,none"] == pytest.approx(0.4429, abs=5e-5)


def test_a_record_without_the_metric_score_key_is_left_out():
    records = [{"acc": 1.0}, {"acc": 0.0}, {"acc": 1.0}, {"other": 1.0}]
    metrics = _run(lambda results: 2 / 3, records, metric_list=[{"metric": "m", "score_key": "acc"}])

    assert metrics["m_stderr_clt,none"] == pytest.approx(np.std([1.0, 0.0, 1.0], ddof=1) / math.sqrt(3))


def test_metric_score_keys_lists_only_entries_that_name_a_metric_and_a_field():
    metric_list = [{"metric": "acc", "score_key": "acc"}, {"metric": "rmse"}, {"metric": "mae", "score_key": ""}, {"score_key": "wcs"}]

    assert metric_score_keys({"metric_list": metric_list}) == {"acc": "acc"}
    assert metric_score_keys({"metric_list": None}) == {}
    assert metric_score_keys(None) == {}


def test_cgav_clue_stderr_uses_wcs_and_ifa():
    # The clue records carry `wcs` and `ifa` and no `score`; the task YAML names the field of each metric.
    config = load_yaml_config(str(Path(cgav_utils.__file__).parent / "cgav_counting_clue.yaml"))
    aggregations = {entry["metric"]: entry["aggregation"] for entry in config["metric_list"]}
    doc = {"index": 1, "category": "event", "type": "A", "clue": json.dumps([{"start": 1, "end": 3}])}
    replies = ['<answer>[["1.00", "3.00"]]</answer>', '<answer>[["1.00", "2.00"]]</answer>', "not valid JSON", '<answer>[["1.00", "3.00"]]</answer>']
    per_doc = [cgav_utils.cgav_process_results_clue(doc, [reply]) for reply in replies]

    task = SimpleNamespace(aggregation=lambda: aggregations, higher_is_better=lambda: {m: True for m in aggregations}, args=None)
    output = TaskOutput(task=task, task_name="cgav_counting_clue", task_config=config)
    for metric in aggregations:
        output.sample_metrics[(metric, "none")] = [record[metric] for record in per_doc]
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()

    wcs = [record["wcs"]["wcs"] for record in per_doc]
    assert wcs[0] == 1.0 and 0.0 < wcs[1] < 1.0 and wcs[2] == 0.0
    assert output.agg_metrics["wcs,none"] == pytest.approx(np.mean(wcs))
    assert output.agg_metrics["wcs_stderr_clt,none"] == pytest.approx(np.std(wcs, ddof=1) / math.sqrt(4))
    assert output.agg_metrics["ifa,none"] == pytest.approx(0.75)
    assert output.agg_metrics["ifa_stderr_clt,none"] == pytest.approx(np.std([1.0, 1.0, 0.0, 1.0], ddof=1) / math.sqrt(4))


def test_stability_metrics_read_the_metric_score_key():
    task = SimpleNamespace(aggregation=lambda: {"m": longvideo_reason_aggregate_format}, higher_is_better=lambda: {"m": True}, args=None)
    output = TaskOutput(task=task, task_name="t", task_config={"repeats": 2, "metric_list": [{"metric": "m", "score_key": "format_score"}]})
    # Two repeats per question: always wrong, but formatted in 3 of the 4 replies.
    output.per_sample_metrics[("m", "none")] = [
        [{"score": 0.0, "format_score": 1.0}, {"score": 0.0, "format_score": 1.0}],
        [{"score": 0.0, "format_score": 1.0}, {"score": 0.0, "format_score": 0.0}],
    ]
    output.calculate_stability_metrics()

    assert output.agg_metrics["m_expected_accuracy,none"] == pytest.approx(0.75)
    assert output.agg_metrics["m_consistency_rate,none"] == pytest.approx(0.5)


def test_a_metric_score_key_is_not_passed_to_the_metric_function():
    entry = {"metric": "exact_match", "aggregation": "mean", "higher_is_better": True, "ignore_case": True, "score_key": "score"}
    task = SimpleNamespace(config=SimpleNamespace(metric_list=[entry], process_results=None))
    ConfigurableTask._prepare_metric_and_aggregation(task)

    assert task._metric_fn_kwargs == {"exact_match": {"ignore_case": True}}
