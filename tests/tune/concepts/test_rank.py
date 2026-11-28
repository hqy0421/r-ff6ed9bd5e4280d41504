import math

import cloudpickle
import pytest

from tune.concepts.flow import ReportRanker, Trial, TrialReport, TrialReportHeap
from tune.iterative.asha import RungHeap


def rp(tid, metric, tiebreakers=None, sort_metric=None):
    t = Trial(tid, {})
    return TrialReport(
        t,
        metric=metric,
        sort_metric=metric if sort_metric is None else sort_metric,
        tiebreaker_metrics=tiebreakers,
        ranker=ReportRanker(list((tiebreakers or {}).keys())),
    )


def test_default_ranker_sorts_by_metric_then_trial_id():
    ranker = ReportRanker()
    a = rp("a", 0.5)
    b = rp("b", 0.5)
    c = rp("c", 0.4)
    assert ranker.is_better(c, a)
    # equal metric -> smaller trial id wins, independent of insertion order
    assert ranker.is_better(a, b)
    assert not ranker.is_better(b, a)
    ordered = sorted([b, a, c], key=ranker.sort_key)
    assert [r.trial_id for r in ordered] == ["c", "a", "b"]


def test_ranker_is_a_total_order_independent_of_order():
    ranker = ReportRanker()
    reports = [rp(tid, 1.0) for tid in ["z", "a", "m", "b"]]
    forward = sorted(reports, key=ranker.sort_key)
    backward = sorted(reversed(reports), key=ranker.sort_key)
    assert [r.trial_id for r in forward] == ["a", "b", "m", "z"]
    assert [r.trial_id for r in backward] == ["a", "b", "m", "z"]


def test_tiebreakers_break_equal_metrics_in_order():
    ranker = ReportRanker(["x", "y"])
    r1 = rp("a", 1.0, {"x": 0.2, "y": 9.0}).with_ranker(ranker)
    r2 = rp("b", 1.0, {"x": 0.1, "y": 9.0}).with_ranker(ranker)
    r3 = rp("c", 1.0, {"x": 0.1, "y": 0.5}).with_ranker(ranker)
    # x decides before y, and trial id is only the last resort
    assert [r.trial_id for r in sorted([r1, r2, r3], key=ranker.sort_key)] == [
        "c",
        "b",
        "a",
    ]


def test_missing_and_non_finite_tiebreakers_are_worst():
    ranker = ReportRanker(["x"])
    finite = rp("a", 1.0, {"x": 0.5}).with_ranker(ranker)
    missing = rp("b", 1.0, {}).with_ranker(ranker)
    nan_v = rp("c", 1.0, {"x": float("nan")}).with_ranker(ranker)
    inf_v = rp("d", 1.0, {"x": float("inf")}).with_ranker(ranker)
    ordered = sorted([missing, nan_v, inf_v, finite], key=ranker.sort_key)
    assert ordered[0].trial_id == "a"
    # +inf is a real extreme, so it beats the invalid values; invalid
    # values are equivalent and finally ordered by trial id (b, c)
    assert [r.trial_id for r in ordered[1:]] == ["d", "b", "c"]


def test_non_finite_primary_metric_can_not_be_best():
    ranker = ReportRanker()
    nan_v = rp("a", float("nan"))
    inf_v = rp("b", float("inf"))
    finite = rp("c", 100.0)
    ordered = sorted([nan_v, inf_v, finite], key=ranker.sort_key)
    # finite < +inf < NaN (invalid)
    assert [r.trial_id for r in ordered] == ["c", "b", "a"]
    # a finite report always beats a NaN one
    assert ranker.is_better(finite, nan_v)
    assert not ranker.is_better(nan_v, finite)


def test_ranker_presort_and_fill_dict_roundtrip():
    ranker = ReportRanker(["x", "y"])
    report = rp("a", 1.0, {"x": 0.5}).with_ranker(ranker)
    data = {}
    ranker.fill_dict(report, data)
    assert data["__tune_tiebreaker__0"] == 0.5
    # missing tiebreaker is materialized as NaN so the engine sorts it last
    assert math.isnan(data["__tune_tiebreaker__1"])
    assert ranker.presort == (
        "__tune_metric__, __tune_tiebreaker__0, "
        "__tune_tiebreaker__1, __tune_trail_id__"
    )


def test_ranker_duplicated_tiebreaker_names_rejected():
    with pytest.raises(ValueError):
        ReportRanker(["x", "x"])


def test_ranker_equality_and_serialization():
    assert ReportRanker(["x"]) == ReportRanker(["x"])
    assert ReportRanker(["x"]) != ReportRanker(["y"])
    restored = cloudpickle.loads(cloudpickle.dumps(ReportRanker(["x"])))
    assert restored == ReportRanker(["x"])


def test_heap_order_is_deterministic_under_ties():
    # The underlying heap keeps the worst report on top. Equal metrics are
    # settled by trial id regardless of insertion order.
    for order in [["a", "b", "c"], ["c", "b", "a"], ["b", "a", "c"]]:
        heap = TrialReportHeap()
        for tid in order:
            heap.push(rp(tid, 1.0))
        # worst (largest trial id) is always popped first
        assert heap.pop().trial_id == "c", order
        assert heap.pop().trial_id == "b", order
        assert heap.pop().trial_id == "a", order


def test_rung_heap_eviction_is_deterministic_under_ties():
    # capacity 2, all metrics equal -> the two lexicographically smallest
    # trial ids always survive regardless of push (completion) order.
    # Whether a specific push is accepted depends on arrival, but the final
    # set of promoted trials never does.
    for order in [["a", "b", "c"], ["c", "b", "a"], ["b", "a", "c"]]:
        rung = RungHeap(2)
        for tid in order:
            rung.push(rp(tid, 1.0))
        kept = sorted(x.trial_id for x in rung.values())
        assert kept == ["a", "b"], order

    # explicitly verify the third push is always the rejected one once the
    # capacity is filled, and the rejected trial is the deterministic loser
    rung = RungHeap(2)
    rung.push(rp("a", 1.0))
    rung.push(rp("b", 1.0))
    assert not rung.push(rp("c", 1.0))  # "c" loses on trial id
    rung = RungHeap(2)
    rung.push(rp("c", 1.0))
    rung.push(rp("b", 1.0))
    assert rung.push(rp("a", 1.0))  # "a" wins, evicting "c" inside the heap
    assert sorted(x.trial_id for x in rung.values()) == ["a", "b"]


def test_rung_heap_never_evicts_a_valid_report_for_a_nan_one():
    rung = RungHeap(2)
    assert rung.push(rp("a", 0.9))
    assert rung.push(rp("b", 0.8))
    # full with valid reports; a NaN report must be rejected on entry
    assert not rung.push(rp("c", float("nan")))
    assert "c" not in rung
    assert sorted(x.trial_id for x in rung.values()) == ["a", "b"]


def test_rung_heap_tiebreaker_decides_eviction():
    ranker = ReportRanker(["x"])
    rung = RungHeap(2)
    assert rung.push(rp("a", 1.0, {"x": 0.9}).with_ranker(ranker))
    assert rung.push(rp("b", 1.0, {"x": 0.1}).with_ranker(ranker))
    assert rung.push(rp("c", 1.0, {"x": 0.5}).with_ranker(ranker))
    # "a" has the worst tiebreaker and must be evicted
    assert sorted(x.trial_id for x in rung.values()) == ["b", "c"]


def test_rung_heap_best_ignores_nan_metrics():
    rung = RungHeap(3)
    rung.push(rp("a", float("nan")))
    assert math.isnan(rung.best)
    rung.push(rp("b", 0.5))
    assert rung.best == 0.5
    # a later NaN can never overwrite the real best
    rung.push(rp("c", float("nan")))
    assert rung.best == 0.5
    rung.push(rp("d", 0.3))
    assert rung.best == 0.3
    assert math.isnan(rung.bests[0])
    assert rung.bests[1:] == [0.5, 0.5, 0.3]


def test_legacy_report_without_ranker_unpickles():
    report = rp("a", 0.5)
    state = report.__getstate__()
    del state["_ranker"]
    del state["_tiebreaker_metrics"]
    legacy = TrialReport.__new__(TrialReport)
    legacy.__setstate__(state)
    assert legacy.ranker == ReportRanker()
    assert legacy.tiebreaker_metrics == {}
    assert math.isfinite(legacy.sort_metric)
