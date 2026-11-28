"""Deterministic ranking rules shared by every tuning path.

Both asynchronous successive halving (ASHA, heap based) and successive
halving (SHA, :class:`~tune.concepts.dataset.StudyResult` based) must promote
trials and pick the final winners with the *same* rule so the completion /
arrival order of trials can never decide who wins when metrics are equal.

The rule, applied independently within each group (partition keys) and
comparable stage (rung), is a total order on :class:`~.TrialReport`:

1. ``sort_metric`` (smaller is always better). A non-finite value
   (``NaN`` / ``+inf`` / ``-inf``) can never be ranked as the best:
   ``NaN`` is treated as the worst possible value, ahead only of another
   ``NaN`` which is then broken by the remaining keys.
2. the optional, explicitly designated tiebreaker metrics, in the given
   order. A missing or non-finite tiebreaker value is treated as the
   worst possible value instead of being sorted as the best.
3. ``trial_id`` ascending, the deterministic final tie breaker.

The same :class:`ReportRanker` is embedded in every report, so the SHA
dataframe path can reproduce the exact ordering through a presort
expression (see :meth:`ReportRanker.presort`).
"""

import math
from typing import Any, List, Optional, Sequence, Tuple

from triad import assert_or_throw

from tune.constants import TUNE_REPORT_ID, TUNE_REPORT_METRIC, TUNE_REPORT_TIEBREAKER

# Sentinel written into a numeric sort column when the underlying value is
# missing or ``NaN``. Fugue / pandas sort NaN last by default, so materializing
# invalid values as NaN guarantees they can never be ranked as the best while
# keeping real infinities (``+inf`` / ``-inf``) as legitimate extreme values.
_INVALID = float("nan")


def _finite_or_invalid(value: Any) -> float:
    """Convert ``value`` to a comparable float, mapping invalid values to
    the worst possible rank value.

    ``None`` and ``NaN`` are considered invalid and become ``NaN`` (sorted
    last by the dataframe engine), so they can never be ranked as the best.
    Real infinities (``+inf`` / ``-inf``) are kept as legitimate extreme
    values, matching pandas sort semantics.
    """
    if value is None:
        return _INVALID
    try:
        v = float(value)
    except (TypeError, ValueError):
        return _INVALID
    if math.isnan(v):
        return _INVALID
    return v


class ReportRanker:
    """The total ordering rule for :class:`~.TrialReport` objects.

    :param tiebreakers: names of extra metrics used, in order, to break
      ties of ``sort_metric``. The values are read from
      :attr:`TrialReport.tiebreaker_metrics`, defaults to None (no extra
      tiebreakers, equal metrics are broken by ``trial_id`` only).

    The object is immutable and serializable (it only holds strings).
    """

    def __init__(self, tiebreakers: Optional[Sequence[str]] = None):
        tb = list(tiebreakers) if tiebreakers is not None else []
        assert_or_throw(
            len(tb) == len(set(tb)),
            ValueError(f"duplicated tiebreaker names: {tb}"),
        )
        self._tiebreakers = tb

    def __eq__(self, other: Any) -> bool:
        return (
            isinstance(other, ReportRanker)
            and self._tiebreakers == other._tiebreakers
        )

    def __hash__(self) -> int:
        return hash(tuple(self._tiebreakers))

    def __repr__(self) -> str:
        return f"ReportRanker(tiebreakers={self._tiebreakers})"

    @property
    def tiebreakers(self) -> List[str]:
        """Names of the designated tiebreaker metrics, in priority order"""
        return list(self._tiebreakers)

    def sort_key(self, report: Any) -> Tuple[Any, ...]:
        """Build a comparable, smaller-better total-order key for a report.

        Every metric contributes an ``(invalid, value)`` pair: valid values
        use ``(0, value)`` and missing / ``NaN`` values use ``(1, 0)``, so
        invalid values always sort after every finite or infinite value and
        never break transitivity the way raw ``NaN`` comparisons would.
        Two reports never compare equal as long as their ``trial_id``
        differs, so the key is a true total order independent of insertion
        or arrival order.
        """
        key: List[Any] = []
        key.extend(_key_part(report.sort_metric))
        metrics = report.tiebreaker_metrics or {}
        for name in self._tiebreakers:
            key.extend(_key_part(metrics.get(name, None)))
        key.append(report.trial_id)
        return tuple(key)

    def is_better(self, report: Any, other: Any) -> bool:
        """Whether ``report`` should be ranked strictly ahead of ``other``"""
        return self.sort_key(report) < self.sort_key(other)

    @property
    def presort(self) -> str:
        """Fugue presort expression reproducing :meth:`sort_key` on a
        result dataframe.

        The presort columns are :data:`~tune.constants.TUNE_REPORT_METRIC`,
        the tiebreaker columns written by
        :meth:`~.TrialReport.fill_dict` and finally
        :data:`~tune.constants.TUNE_REPORT_ID` (the trial id) so ties are
        always resolved deterministically. Every column sorts ascending
        because all values are smaller-better; invalid values are
        materialized as ``NaN`` which the engine sorts last.
        """
        cols = [TUNE_REPORT_METRIC]
        cols.extend(
            f"{TUNE_REPORT_TIEBREAKER}{i}" for i in range(len(self._tiebreakers))
        )
        cols.append(TUNE_REPORT_ID)
        return ", ".join(cols)

    def fill_dict(self, report: Any, data: dict) -> dict:
        """Fill a result dataframe row with the columns needed by
        :attr:`presort`.
        """
        data[TUNE_REPORT_METRIC] = _finite_or_invalid(report.sort_metric)
        metrics = report.tiebreaker_metrics or {}
        for i, name in enumerate(self._tiebreakers):
            data[f"{TUNE_REPORT_TIEBREAKER}{i}"] = _finite_or_invalid(
                metrics.get(name, None)
            )
        return data


def _key_part(value: Any) -> Tuple[int, float]:
    """Rank-key fragment for one metric value.

    ``(0, value)`` for valid values (including real infinities) and
    ``(1, 0.0)`` for missing / ``NaN`` values, which must always lose.
    """
    v = _finite_or_invalid(value)
    if math.isnan(v):
        return (1, 0.0)
    return (0, v)
