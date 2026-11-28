import heapq
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Set

from triad import SerializableRLock
from triad.utils.convert import to_datetime
from tune._utils import to_base64
from tune.concepts.flow.rank import ReportRanker
from tune.concepts.flow.trial import Trial
from tune.concepts.space.parameters import TuningParametersTemplate, to_template
from tune.constants import TUNE_REPORT, TUNE_REPORT_ID

# The ranking rule used when a report (or a deserialized legacy report)
# does not carry an explicit ranker.
_DEFAULT_RANKER = ReportRanker()


class TrialReport:
    """The result from running the objective. It is immutable.

    :param trial: the original trial sent to the objective
    :param metric: the raw metric from the objective output
    :param params: updated parameters based on the trial input, defaults to None.
      If none, it means the params from the trial was not updated, otherwise
      it is an object convertible to ``TuningParametersTemplate``
      by :func:`~tune.concepts.space.parameters.to_template`
    :param metadata: metadata from the objective output, defaults to None
    :param cost: cost to run the objective, defaults to 1.0
    :param rung: number of rungs in the current objective, defaults to 0. This is
      for iterative problems
    :param sort_metric: the metric for comparison, defaults to None. It must be
      smaller better. If not set, it implies the ``metric`` is ``sort_metric`` and
      it is smaller better
    :param tiebreaker_metrics: extra metrics designated to break ties of
      ``sort_metric``, defaults to None. Only the names configured on the
      :class:`~tune.concepts.flow.rank.ReportRanker` are used; missing or
      non-finite values are always ranked as the worst instead of as the best
    :param ranker: the deterministic ranking rule shared with the judges and
      :class:`~tune.concepts.dataset.StudyResult`, defaults to None which means
      a ranker without extra tiebreakers
    :param log_time: the time generating this report, defaults to None. If None, current
      time will be used

    .. attention::

        This class is not for users to construct directly.

    """

    def __init__(
        self,
        trial: Trial,
        metric: Any,
        params: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
        cost: float = 1.0,
        rung: int = 0,
        sort_metric: Any = None,
        tiebreaker_metrics: Optional[Dict[str, float]] = None,
        ranker: Optional[ReportRanker] = None,
        log_time: Any = None,
    ):
        self._trial = trial.with_dfs({})
        self._metric = float(metric)
        self._cost = float(cost)
        self._rung = rung
        self._sort_metric = self._metric if sort_metric is None else float(sort_metric)
        if params is None:
            self._params = trial.params
        else:
            self._params = to_template(params)
        self._metadata = metadata or {}
        self._tiebreaker_metrics = dict(tiebreaker_metrics or {})
        self._ranker = ranker or _DEFAULT_RANKER
        self._log_time = datetime.now() if log_time is None else to_datetime(log_time)

    def copy(self) -> "TrialReport":
        """Copy the current object.

        :return: the copied object

        .. note::
            This is shallow copy, but it is also used by `__deepcopy__`
            of this object. This is because we disable deepcopy
            of TrialReport.
        """
        return TrialReport(
            trial=self.trial,
            metric=self.metric,
            params=self._params,
            metadata=self._metadata,
            cost=self._cost,
            rung=self._rung,
            sort_metric=self._sort_metric,
            tiebreaker_metrics=self._tiebreaker_metrics,
            ranker=self._ranker,
            log_time=self.log_time,
        )

    def __repr__(self) -> str:
        return repr(
            dict(
                trial=self.trial,
                metric=self.metric,
                params=self._params,
                metadata=self._metadata,
                cost=self._cost,
                rung=self._rung,
                sort_metric=self._sort_metric,
                tiebreaker_metrics=self._tiebreaker_metrics,
                log_time=self.log_time,
            )
        )

    def __copy__(self) -> "TrialReport":
        """Shallow copy"""
        return self.copy()

    def __deepcopy__(self, memo: Any) -> "TrialReport":
        """(Enforced) shallow copy"""
        return self.copy()

    @property
    def log_time(self) -> datetime:
        """The time generating this report"""
        return self._log_time

    def reset_log_time(self) -> "TrialReport":
        """Reset :meth:`~.log_time` to now"""
        res = self.copy()
        res._log_time = datetime.now()
        return res

    @property
    def trial(self) -> Trial:
        """The original trial sent to the objective"""
        return self._trial

    @property
    def trial_id(self) -> str:
        """:meth:`tune.concepts.flow.trial.Trial.trial_id`"""
        return self.trial.trial_id

    @property
    def metric(self) -> float:
        """The raw metric from the objective output"""
        return self._metric

    @property
    def sort_metric(self) -> float:
        """The metric for comparison"""
        return self._sort_metric

    @property
    def cost(self) -> float:
        """The cost to run the objective"""
        return self._cost

    @property
    def rung(self) -> int:
        """The number of rungs in the current objective, defaults to 0. This is
        for iterative problems
        """
        return self._rung

    @property
    def params(self) -> TuningParametersTemplate:
        """The parameters used by the objective to generate the
        :meth:`~.metric`
        """
        return self._params

    @property
    def metadata(self) -> Dict[str, Any]:
        """The metadata from the objective output"""
        return self._metadata

    @property
    def tiebreaker_metrics(self) -> Dict[str, float]:
        """The extra metrics that may break ties of :meth:`~.sort_metric`"""
        return self._tiebreaker_metrics

    @property
    def ranker(self) -> ReportRanker:
        """The deterministic ranking rule applied to this report"""
        return self._ranker

    def with_ranker(self, ranker: ReportRanker) -> "TrialReport":
        """Construct a new report object with the new ranking rule

        :param ranker: new ranker
        :return: a new object with the updated ranker
        """
        t = self.copy()
        t._ranker = ranker
        return t

    def with_tiebreaker_metrics(
        self, tiebreaker_metrics: Dict[str, float]
    ) -> "TrialReport":
        """Construct a new report object with the new tiebreaker metrics

        :param tiebreaker_metrics: new extra tiebreaker metrics
        :return: a new object with the updated tiebreaker metrics
        """
        t = self.copy()
        t._tiebreaker_metrics = dict(tiebreaker_metrics)
        return t

    def with_cost(self, cost: float) -> "TrialReport":
        """Construct a new report object with the new ``cost``

        :param cost: new cost
        :return: a new object with the updated value
        """
        t = self.copy()
        t._cost = cost
        return t

    def with_rung(self, rung: int) -> "TrialReport":
        """Construct a new report object with the new ``rung``

        :param rung: new rung
        :return: a new object with the updated value
        """
        t = self.copy()
        t._rung = rung
        return t

    def with_sort_metric(self, sort_metric: Any) -> "TrialReport":
        """Construct a new report object with the new ``sort_metric``

        :param sort_metric: new sort_metric
        :return: a new object with the updated value
        """
        t = self.copy()
        t._sort_metric = float(sort_metric)
        return t

    def generate_sort_metric(self, min_better: bool, digits: int) -> "TrialReport":
        """Construct a new report object with the new derived``sort_metric``

        :param min_better: whether the current :meth:`~.metric` is smaller better
        :param digits: number of digits to keep in ``sort_metric``
        :return: a new object with the updated value
        """
        t = self.copy()
        t._sort_metric = (
            round(self.metric, digits) if min_better else -round(self.metric, digits)
        )
        return t

    def __getstate__(self) -> Dict[str, Any]:
        keys = [
            "_trial",
            "_metric",
            "_params",
            "_metadata",
            "_cost",
            "_rung",
            "_sort_metric",
            "_tiebreaker_metrics",
            "_ranker",
            "_log_time",
        ]
        return {k: self.__dict__[k] for k in keys}

    def __setstate__(self, d: Dict[str, Any]) -> None:
        for k, v in d.items():
            self.__dict__[k] = v
        # Backward compatibility: reports pickled before the deterministic
        # ranking rule was introduced carry neither field.
        self.__dict__.setdefault("_tiebreaker_metrics", {})
        self.__dict__.setdefault("_ranker", _DEFAULT_RANKER)

    def fill_dict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Fill a row of :class:`~tune.concepts.dataset.StudyResult` with
        the report information

        :param data: a row (as dict) from :class:`~tune.concepts.dataset.StudyResult`
        :return: the updated ``data``
        """
        data[TUNE_REPORT_ID] = self.trial_id
        data[TUNE_REPORT] = to_base64(self)
        self._ranker.fill_dict(self, data)
        return data


class TrialReportHeap:
    """A heap of :class:`TrialReport` ordered by the deterministic
    :class:`~tune.concepts.flow.rank.ReportRanker` embedded in each report.

    Popping always returns the worst report of the heap (smaller-better
    ordering), so keeping a fixed capacity retains the best reports without
    the outcome depending on insertion order. Equal metrics are broken by
    the designated tiebreaker metrics and finally by ``trial_id``.

    :param min_heap: deprecated and ignored. The ordering is fully
      determined by :attr:`TrialReport.ranker`; it is kept only for
      backward compatibility of the constructor.
    """

    class _Wrapper:
        def __init__(self, report: TrialReport, min_heap: bool):
            self.report = report

        def __lt__(self, other: "TrialReportHeap._Wrapper") -> bool:
            # heapq is a min heap, while the rung heaps keep the *worst*
            # report on top to evict it. Therefore order by the reversed
            # ranking key: the largest key (worst report) is the smallest
            # wrapper. Every internal path embeds the same ranker in all
            # reports of one heap; fall back to this report's rule if a
            # heap is ever populated with mixed configurations directly.
            ranker = self.report.ranker
            if other.report.ranker == ranker:
                return ranker.sort_key(other.report) < ranker.sort_key(self.report)
            return other.report.ranker.sort_key(
                other.report
            ) < self.report.ranker.sort_key(self.report)

        @property
        def trial_id(self) -> str:
            return self.report.trial_id

    def __init__(self, min_heap: bool = True):
        self._data: List[TrialReportHeap._Wrapper] = []
        self._ids: Set[str] = set()
        self._min_heap = min_heap

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, tid: str) -> bool:
        return tid in self._ids

    def values(self) -> Iterable[TrialReport]:
        for x in self._data:
            yield x.report

    def push(self, report: TrialReport) -> None:
        w = TrialReportHeap._Wrapper(report, self._min_heap)
        if w.trial_id in self._ids:
            self._data = [x if x.trial_id != w.trial_id else w for x in self._data]
            heapq.heapify(self._data)
        else:
            self._ids.add(w.trial_id)
            heapq.heappush(self._data, w)

    def pop(self) -> TrialReport:
        w = heapq.heappop(self._data)
        self._ids.remove(w.trial_id)
        return w.report


class TrialReportLogger:
    def __init__(self, new_best_only: bool = False):
        self._lock = SerializableRLock()
        self._best_report: Optional[TrialReport] = None
        self._new_best_only = new_best_only

    def on_report(self, report: TrialReport) -> bool:
        with self._lock:
            updated = False
            if self._best_report is None or report.ranker.is_better(
                report, self._best_report
            ):
                self._best_report = report
                updated = True
            if updated or not self._new_best_only:
                self.log(report)
            return updated

    def log(self, report: TrialReport) -> None:  # pragma: no cover
        pass

    @property
    def best(self) -> Optional[TrialReport]:
        with self._lock:
            return self._best_report
