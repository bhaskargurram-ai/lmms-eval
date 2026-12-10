"""MMVU open-ended scoring: the rule layer credits only replies that really contain the reference.

Before this check, an empty reply was a "substring" of every reference and a one-letter reply was a
substring of most of them, so both were scored correct and never reached the GPT judge.
"""

from types import SimpleNamespace

import pytest

from lmms_eval.tasks.mmvu import utils


def open_ended(answer):
    return {"id": "q1", "question_type": "open-ended", "question": "Which one?", "answer": answer, "video_path": "videos/Computer_Science/q1.mp4"}


def rule_based(answer, reply):
    return utils.evaluate_with_rule_based(open_ended(answer), reply)


class StubJudge:
    """Stands in for the GPT judge and records what it was asked to grade."""

    def __init__(self, verdict):
        self.verdict = verdict
        self.predictions = []

    def __call__(self, question, prediction, ground_truth):
        self.predictions.append(prediction)
        return SimpleNamespace(is_correct=self.verdict)


@pytest.fixture
def judge(monkeypatch):
    stub = StubJudge(verdict=False)
    monkeypatch.setattr(utils, "_get_pipeline", lambda: stub)
    return stub


@pytest.mark.parametrize("reply", ["", " ", "\n\t "])
@pytest.mark.parametrize("answer", ["Depth-First Search (DFS)", "capacitor", "2.4", "n + k"])
def test_empty_reply_is_not_accepted_by_the_rule_layer(answer, reply):
    assert rule_based(answer, reply) is False


@pytest.mark.parametrize(
    "answer, reply",
    [
        ("Depth-First Search (DFS)", "a"),
        ("Depth-First Search (DFS)", "-"),
        ("Depth-First Search (DFS)", "first"),
        ("High-pass filter", "a"),
        ("High-pass filter", "filter"),
        ("capacitor", "cap"),
        ("capacitor", "t"),
        ("lunar eclipse", "e"),
        ("Gastro-Oesophageal Reflux Disease (GORD)", "gord"),
    ],
)
def test_fragment_of_the_reference_is_not_accepted_by_the_rule_layer(answer, reply):
    assert rule_based(answer, reply) is False


@pytest.mark.parametrize("reply", ["qwerty nonsense", "a", "k = n"])
def test_answer_made_only_of_short_words_is_not_matched_vacuously(reply):
    # Every word of "n + k" is 2 characters or fewer, so the word-level check had nothing to compare.
    assert rule_based("n + k", reply) is False


@pytest.mark.parametrize(
    "answer, reply",
    [
        ("Depth-First Search (DFS)", "Depth-First Search (DFS)"),
        ("Depth-First Search (DFS)", "  depth-first   SEARCH (dfs) "),
        ("Depth-First Search (DFS)", "The algorithm is depth-first search (DFS)."),
        ("capacitor", "It is a capacitor."),
        ("2.4 m/s", "2.40 m/s"),
        ("lunar eclipse", "an eclipse of the lunar kind"),
        ("O(n²)", "The complexity is O(n^2)"),
        ("n + k", "n + k"),
    ],
)
def test_correct_replies_are_still_accepted(answer, reply):
    assert rule_based(answer, reply) is True


def test_empty_reply_is_left_to_the_judge(judge):
    correct, method = utils.evaluate_with_llm_judge(open_ended("Depth-First Search (DFS)"), "")
    assert (correct, method) == (False, "gpt-based")
    assert judge.predictions == [""]


def test_fragment_is_left_to_the_judge_which_can_still_accept_it(judge):
    judge.verdict = True
    correct, method = utils.evaluate_with_llm_judge(open_ended("Gastro-Oesophageal Reflux Disease (GORD)"), "GORD")
    assert (correct, method) == (True, "gpt-based")
    assert judge.predictions == ["GORD"]


def test_exact_answer_is_accepted_without_calling_the_judge(judge):
    correct, method = utils.evaluate_with_llm_judge(open_ended("Depth-First Search (DFS)"), "Depth-First Search (DFS)")
    assert (correct, method) == (True, "rule-based")
    assert judge.predictions == []


def test_process_results_scores_an_empty_reply_as_incorrect(judge):
    result = utils.mmvu_process_results(open_ended("capacitor"), [""])["accuracy"]
    assert result["correct"] == 0
    assert result["eval_method"] == "gpt-based"


# Multiple-choice questions are scored by the rule layer alone (#1763).
CHOICES = {"A": "mitosis", "B": "meiosis", "C": "binary fission", "D": "budding", "E": "fragmentation"}


def multiple_choice(answer, choices=CHOICES):
    return {"id": "q2", "question_type": "multiple-choice", "question": "How does it divide?", "answer": answer, "choices": choices, "video_path": "videos/Biology/q2.mp4"}


def credited(reply, choices=CHOICES):
    """The golds for which the reply would be scored correct."""
    return "".join(gold for gold in "ABCDE" if utils.evaluate_with_rule_based(multiple_choice(gold, choices), reply))


@pytest.mark.parametrize(
    "reply, expected",
    [
        # The cases from #1763: a rejected option, an option's text in the explanation, the article "a", "N/A".
        ("Option B (meiosis) and option D are wrong; the answer is C.", "C"),
        ("The answer is C. The cell divides by binary fission, not as a result of mitosis.", "C"),
        ("It is a C.", ""),
        ("N/A", ""),
        ("I would pick a budding or a fragmentation answer.", ""),
    ],
)
def test_multiple_choice_reply_is_credited_for_at_most_its_stated_answer(reply, expected):
    assert credited(reply) == expected


@pytest.mark.parametrize("reply", ["C", "C.", "(C)", "**C**", "Answer: C", "C. binary fission", "The correct option is C"])
def test_multiple_choice_direct_answers_are_still_accepted(reply):
    assert credited(reply) == "C"


@pytest.mark.parametrize(
    "reply, expected",
    [
        # mmvu_val_cot asks to conclude with "Therefore, the final answer is: $LETTER"; a first guess does not count.
        ("A\n\nThe cell splits into two equal halves without a spindle.\n\nTherefore, the final answer is: C", "C"),
        ("Step 1: B is wrong because no gametes form. Step 2: D needs a bud. Therefore, the final answer is: C", "C"),
        ("Therefore, the final answer is: **C**", "C"),
        # The prompt writes "$LETTER"; models often keep the "$".
        ("The video shows a bacterium.\n\nTherefore, the final answer is: $C", "C"),
        ("Therefore, the final answer is: $C$.", "C"),
        ("Therefore, the final answer is: binary fission", "C"),
        ("Therefore, the final answer is: (A) or b", ""),
        ("A\n\nTherefore, the final answer is: C.\n\nOn second thought, the answer is D.", ""),
    ],
)
def test_multiple_choice_cot_reply_is_read_at_its_final_answer(reply, expected):
    assert credited(reply) == expected


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("Weighing the options, the cell splits in two.\n\nSo the answer is:\nC: binary fission", "C"),
        ("A: mitosis\nB: meiosis\nC: binary fission\nD: budding\nE: fragmentation", ""),
    ],
)
def test_multiple_choice_restated_option_is_read_only_when_it_is_the_only_one(reply, expected):
    assert credited(reply) == expected


def test_multiple_choice_option_text_is_compared_with_the_same_normalisation():
    choices = dict(CHOICES, C="binary fission .")
    assert credited("Binary fission.", choices) == "C"
    assert credited("binary fission", choices) == "C"


def test_process_results_logs_the_letter_it_scores():
    reply = "Option B (meiosis) and option D are wrong; the answer is C."
    for gold, correct in [("B", 0), ("C", 1)]:
        result = utils.mmvu_process_results(multiple_choice(gold), [reply])["accuracy"]
        assert (result["pred_answer"], result["correct"], result["eval_method"]) == ("C", correct, "rule-based")
