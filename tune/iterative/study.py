from typing import Any, Callable, Dict, Iterable, Optional

import fsspec
from fsspec.implementations.dirfs import DirFileSystem

from tune.concepts.dataset import StudyResult, TuneDataset, _get_trials_from_row
from tune.concepts.flow import (
    RemoteTrialJudge,
    ReportRanker,
    TrialCallback,
    TrialJudge,
)
from tune.constants import TUNE_REPORT_ADD_SCHEMA, TUNE_REPORT_TIEBREAKER
from tune.iterative.objective import IterativeObjectiveFunc


class IterativeStudy:
    def __init__(
        self,
        objective: IterativeObjectiveFunc,
        checkpoint_path: str,
        ranker: Optional[ReportRanker] = None,
    ):
        self._objective = objective
        self._checkpoint_path = checkpoint_path
        self._ranker = ranker or ReportRanker()

    @property
    def _output_schema(self) -> str:
        schema = f"*,{TUNE_REPORT_ADD_SCHEMA}"
        for i in range(len(self._ranker.tiebreakers)):
            schema += f",{TUNE_REPORT_TIEBREAKER}{i}:double"
        return schema

    def optimize(self, dataset: TuneDataset, judge: TrialJudge) -> StudyResult:
        callback = TrialCallback(judge)

        res = dataset.data.per_row().transform(
            self._compute,
            schema=self._output_schema,
            callback=callback.entrypoint,
        )

        return StudyResult(dataset=dataset, result=res, ranker=self._ranker)

    def _compute(
        self,
        df: Iterable[Dict[str, Any]],
        entrypoint: Callable[[str, Dict[str, Any]], Any],
    ) -> Iterable[Dict[str, Any]]:
        fs, uri = fsspec.core.url_to_fs(self._checkpoint_path)
        fs.makedirs(uri, exist_ok=True)
        ck_fs = DirFileSystem(path=uri, fs=fs)
        for row in df:
            for trial in _get_trials_from_row(row):
                rjudge = RemoteTrialJudge(entrypoint)
                self._objective.copy().run(trial, rjudge, ck_fs)
                if rjudge.report is not None:
                    yield rjudge.report.fill_dict(dict(row))
