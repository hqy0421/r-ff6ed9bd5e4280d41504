"""End-to-end checks that SHA and ASHA apply the same deterministic ranking
rule and the winners / promoted trials never depend on completion order.
"""

import math
from typing import Dict, List

import pandas as pd
from fugue import FugueWorkflow

from tune import (
    Grid,
    ReportRanker,
    Space,
    TrialReport,
    optimize_by_continuous_asha,
    optimize_by_sha,
)
from tune._utils.serialization import from_base64
from tune.concepts.dataset import TuneDatasetBuilder
from tune.constants import TUNE_REPORT
from tune.iterative.objective import IterativeObjectiveFunc


class _MetricObjective(IterativeObjectiveFunc):
    """Objective whose metric is looked up from a class-level table.

    The table maps ``a -> metric per rung`` so tests can engineer exact
    ties, tiebreaker differences and invalid values.
    """

    METRICS: Dict[int, List[float]] = {}
    TIEBREAKERS: Dict[int, List[float]] = {}

    def copy(self) -> "_MetricObjective":
        return _MetricObjective()

    def run_single_iteration(self) -> TrialReport:
        trial = self.current_trial
        a = trial.params.simple_value["a"]
        rung = self.rung
        metric = self.METRICS[a][rung]
        tb = {}
        if a in self.TIEBREAKERS:
            tb["x"] = self.TIEBREAKERS[a][rung]
        return TrialReport(self.current_trial, metric=metric, tiebreaker_metrics=tb)


def _build_dag(tmpdir, space: Space, shuffle: bool):
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=shuffle)
    return dag, dataset


def test_sha_tie_resolved_by_trial_id_not_arrival(tmpdir):
    # all four configs produce the identical metric at every rung
    _MetricObjective.METRICS = {a: [1.0, 1.0, 1.0] for a in range(4)}
    _MetricObjective.TIEBREAKERS = {}
    space = Space(a=Grid(*range(4)))

    winners = []
    for shuffle in (False, True):
        dag, dataset = _build_dag(tmpdir, space, shuffle)
        res = optimize_by_sha(
            _MetricObjective(),
            dataset,
            plan=[(1.0, 3), (1.0, 2), (1.0, 1)],
            checkpoint_path=str(tmpdir),
        )
        res.result(1).yield_dataframe_as("r")
        out = dag.run()["r"].as_dict_iterable()
        winners.append([from_base64(r[TUNE_REPORT]).trial.trial_id for r in out][0])

    # the deterministic smallest trial id wins regardless of row order
    assert winners[0] == winners[1]


def test_sha_tiebreaker_picks_winner(tmpdir):
    # equal main metric everywhere, tiebreaker "x" decides
    _MetricObjective.METRICS = {a: [1.0, 1.0] for a in range(3)}
    _MetricObjective.TIEBREAKERS = {
        0: [0.9, 0.9],
        1: [0.1, 0.1],  # best tiebreaker -> should win despite trial id
        2: [0.5, 0.5],
    }
    ranker = ReportRanker(["x"])
    space = Space(a=Grid(*range(3)))

    dag, dataset = _build_dag(tmpdir, space, shuffle=False)
    res = optimize_by_sha(
        _MetricObjective(),
        dataset,
        plan=[(1.0, 2), (1.0, 1)],
        checkpoint_path=str(tmpdir),
        ranker=ranker,
    )
    res.result(1).yield_dataframe_as("r")
    row = list(dag.run()["r"].as_dict_iterable())[0]
    report = from_base64(row[TUNE_REPORT])
    assert report.trial.params.simple_value["a"] == 1
    assert report.ranker == ranker


def test_sha_missing_tiebreaker_never_wins(tmpdir):
    _MetricObjective.METRICS = {a: [1.0, 1.0] for a in range(3)}
    # config 0 has the smallest trial id but an invalid (missing) tiebreaker
    _MetricObjective.TIEBREAKERS = {
        1: [0.8, 0.8],
        2: [0.2, 0.2],
    }
    ranker = ReportRanker(["x"])
    space = Space(a=Grid(*range(3)))

    dag, dataset = _build_dag(tmpdir, space, shuffle=False)
    res = optimize_by_sha(
        _MetricObjective(),
        dataset,
        plan=[(1.0, 2), (1.0, 1)],
        checkpoint_path=str(tmpdir),
        ranker=ranker,
    )
    res.result(1).yield_dataframe_as("r")
    row = list(dag.run()["r"].as_dict_iterable())[0]
    # config 2 (finite tiebreaker 0.2) must beat config 0 (missing value)
    assert from_base64(row[TUNE_REPORT]).trial.params.simple_value["a"] == 2


def test_sha_nan_primary_metric_never_wins(tmpdir):
    # config 0 has the smallest id but an invalid (NaN) metric; it must not
    # be ranked best even though its id would win every tie.
    _MetricObjective.METRICS = {
        0: [float("nan"), float("nan")],
        1: [5.0, 5.0],
        2: [2.0, 2.0],
    }
    _MetricObjective.TIEBREAKERS = {}
    space = Space(a=Grid(0, 1, 2))

    dag, dataset = _build_dag(tmpdir, space, shuffle=False)
    res = optimize_by_sha(
        _MetricObjective(),
        dataset,
        plan=[(1.0, 2), (1.0, 1)],
        checkpoint_path=str(tmpdir),
    )
    res.result(1).yield_dataframe_as("r")
    row = list(dag.run()["r"].as_dict_iterable())[0]
    winner = from_base64(row[TUNE_REPORT])
    assert winner.trial.params.simple_value["a"] == 2
    assert math.isfinite(winner.sort_metric)


def test_asha_tie_resolved_by_trial_id_not_completion_order():
    from tune.iterative.asha import ASHAJudge

    ranker = ReportRanker()

    def rp(tid, metric, rung=0):
        from tune.concepts.flow import Trial

        return TrialReport(Trial(tid, {}), metric=metric, rung=rung)

    def run(order):
        # rung 0 keeps 2 of 3, the later rungs only consume promoted trials.
        # All rung-0 metrics tie, so which two trials finally occupy the
        # rung must be decided by trial id rather than completion order.
        judge = ASHAJudge(
            schedule=[(1.0, 2), (1.0, 1), (1.0, 1)], ranker=ranker
        )
        for tid in order:
            judge.judge(rp(tid, 0.5, 0))
        # inspect the surviving trials in the first rung heap
        partition = judge._get_judge(rp("a", 0.5, 0).trial)
        return sorted(x.trial_id for x in partition._rungs[0].values())

    # ASHA promotes as trials arrive, so the *transient* rejected trial can
    # depend on arrival order. The guaranteed invariant is that the final
    # set of trials holding the rung's budget is identical regardless of it.
    order_1 = run(["a", "b", "c"])
    order_2 = run(["c", "b", "a"])
    order_3 = run(["b", "a", "c"])
    assert order_1 == order_2 == order_3 == ["a", "b"]


def test_asha_end_to_end_tie_breaking(tmpdir):
    _MetricObjective.METRICS = {a: [1.0, 1.0, 1.0, 1.0] for a in range(4)}
    _MetricObjective.TIEBREAKERS = {}
    space = Space(a=Grid(*range(4)))

    winners = []
    for shuffle in (False, True):
        dag, dataset = _build_dag(tmpdir, space, shuffle)
        res = optimize_by_continuous_asha(
            _MetricObjective(),
            dataset,
            plan=[(1.0, 3), (1.0, 2), (1.0, 1), (1.0, 1)],
            checkpoint_path=str(tmpdir),
        )
        res.result(1).yield_dataframe_as("r")
        out = list(dag.run()["r"].as_dict_iterable())
        winners.append(from_base64(out[0][TUNE_REPORT]).trial_id)
    assert winners[0] == winners[1]


def test_group_ranking_is_independent(tmpdir):
    # two partition groups, each with its own best; ranking in one group
    # must not influence the other.
    df = pd.DataFrame({"g": [0, 1], "v": [1, 1]})
    space = Space(a=Grid(*range(3)))
    ranker = ReportRanker()

    class GroupObjective(IterativeObjectiveFunc):
        def copy(self):
            return GroupObjective()

        def run_single_iteration(self) -> TrialReport:
            trial = self.current_trial
            g = trial.keys[0]
            a = trial.params.simple_value["a"]
            # in group 0 all metrics tie; in group 1 larger a is better,
            # and since sort metric is smaller-better use the negated value
            metric = 1.0 if g == 0 else -float(a)
            return TrialReport(self.current_trial, metric=metric)

    dag = FugueWorkflow()
    dataset = (
        TuneDatasetBuilder(space, str(tmpdir))
        .add_df("x", dag.df(df).partition_by("g"))
        .build(dag, shuffle=False)
    )
    res = optimize_by_sha(
        GroupObjective(),
        dataset,
        plan=[(1.0, 1)],
        checkpoint_path=str(tmpdir),
        ranker=ranker,
    )
    res.result(1).yield_dataframe_as("r")
    rows = list(dag.run()["r"].as_dict_iterable())
    by_group = {}
    for r in rows:
        rep = from_base64(r[TUNE_REPORT])
        by_group[rep.trial.keys[0]] = rep.trial.params.simple_value["a"]
    # group 0: tie -> smallest a (0); group 1: largest metric -> largest a (2)
    assert by_group == {0: 0, 1: 2}
