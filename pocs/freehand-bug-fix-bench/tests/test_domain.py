from bench.domain import Verdict, parse_verdict
from bench.reviewer import review_prompt


def test_verdict_is_read_from_the_first_verdict_line():
    assert parse_verdict("VERDICT: APPROVE\n- fine") == Verdict.APPROVE
    assert parse_verdict("intro\nverdict: reject - wrong rounding") == Verdict.REJECT


def test_reply_without_verdict_is_unknown_not_approved():
    assert parse_verdict("looks good to me") == Verdict.UNKNOWN


def test_reviewer_is_told_whether_the_original_tests_pass():
    assert "still fail" in review_prompt("bug", "diff", False)
    assert "tests pass" in review_prompt("bug", "diff", True)
