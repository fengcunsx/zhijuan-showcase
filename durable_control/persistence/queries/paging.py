"""The scan window and page shape shared by every Engine query.

A phase asks for at most ``scan_limit`` candidates starting after ``cursor``,
restricted to the current *scan generation*. Two separate bounds define a
generation, and they are not interchangeable:

* ``version_horizon`` bounds **membership**. Every candidate row carries a
  ``candidacy_version``: the activity version of the transaction that last
  changed whether, or where, the row appears in any Engine stream. Writers are
  serialised by ``BEGIN IMMEDIATE``, so that counter is strictly monotone across
  commits in a way no wall clock is — two commits in the same microsecond, or
  from a process whose clock runs behind, still receive distinct, ordered
  versions. A row whose version is above the horizon entered (or re-entered) the
  candidate set after the generation started and belongs to the next one.
* ``due_horizon_us`` bounds **time-driven** entry. Some rows become candidates
  without any commit, simply because a deadline passes. Those streams also
  require the deadline to be no later than the instant the generation started,
  so an old row that falls due mid-generation waits for the next generation
  rather than extending this one.

Records that were examined but did not pass their gate still advance the cursor,
so a permanently ineligible head cannot starve everything behind it. A record
that was *eligible* but not acted on because a budget ran out has not been
examined, and the caller must not advance past it; :attr:`Page.cursors` exists so
that the caller can stop the cursor on exactly the last record it examined.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar

CandidateT = TypeVar("CandidateT")


@dataclass(frozen=True, slots=True)
class ScanWindow:
    """One phase's bounded view of its candidates.

    Args:
        scan_limit: Maximum candidates returned in one query page.
        cursor: Exclusive stable-order key after which to resume; None starts at
            the first candidate.
        version_horizon: Largest candidacy version admitted to this generation;
            None disables the membership bound.
        due_horizon_us: Latest time-driven deadline admitted to this generation;
            None leaves the query bounded only by its cycle instant.
        beyond_horizon: Select only candidates outside the generation bounds for
            an end-of-generation immediate-backlog probe.

    Example:
        A P5 scan with ``scan_limit=40`` and ``version_horizon=120`` continues
        after its last examined ``(priority, created_at_us, run_id)`` key; a Run
        committed at activity version 121 is deferred to the next generation.
    """

    scan_limit: int = 100
    cursor: tuple[object, ...] | None = None
    version_horizon: int | None = None
    due_horizon_us: int | None = None
    beyond_horizon: bool = False

    def due_bound(self, now_us: int) -> int:
        """Return the latest deadline a time-driven stream may select.

        Args:
            now_us: Cycle's injected clock instant in Unix microseconds.

        Returns:
            The lesser of ``now_us`` and ``due_horizon_us``, or ``now_us`` if no
            due horizon is set.

        Example:
            With cycle time 500 and generation due horizon 450, a deadline query
            uses 450 so a row becoming due at 475 remains for the next generation.
        """
        if self.due_horizon_us is None:
            return now_us
        return min(now_us, self.due_horizon_us)

    def version_bound(self) -> int:
        """Return the largest candidacy version this window admits.

        Returns:
            Configured candidacy version horizon, or ``2**62`` as an effectively
            unbounded ceiling for positive database versions.

        Example:
            A P3 generation captured at activity version 120 returns 120; its
            end probe sets ``beyond_horizon=True`` to look for newer rows.
        """
        return 2**62 if self.version_horizon is None else self.version_horizon


@dataclass(frozen=True, slots=True)
class Page(Generic[CandidateT]):
    """One page of candidates and where each of them sits in the scan order.

    Args:
        candidates: Rows returned in the query's stable total order.
        cursors: Cursor key aligned with each candidate; a caller that examined
            only the first k rows resumes after ``cursors[k - 1]``.
        exhausted: Whether fewer than ``scan_limit`` rows were returned, meaning
            this page reached the end of the generation.

    Example:
        P5 receives 20 candidates and cursor keys. If its action budget allows
        only the first 3 to be examined, it resumes after ``cursors[2]`` and
        leaves candidate 4 eligible for the next pass.
    """

    candidates: tuple[CandidateT, ...]
    cursors: tuple[tuple[object, ...], ...]
    exhausted: bool

    @property
    def next_cursor(self) -> tuple[object, ...] | None:
        """Return the key after the last row of the page.

        Returns:
            Last candidate's key, or None for an empty page. It is safe to use
            only if every candidate was examined; otherwise resume at the key
            corresponding to the last examined row.

        Example:
            After examining an entire page ending at ``run-novel7-ch12``, the
            phase resumes after that candidate's stable query key.
        """
        return self.cursors[-1] if self.cursors else None


def page_of(
    candidates: tuple[CandidateT, ...],
    *,
    scan_limit: int,
    cursor_of: Callable[[CandidateT], tuple[Any, ...]],
) -> Page[CandidateT]:
    """Wrap a query's rows into a :class:`Page`.

    Args:
        candidates: Rows already fetched in the query's stable total order.
        scan_limit: Limit passed to that query; used to determine whether its
            generation is exhausted.
        cursor_of: Projection from each candidate to the exact key used by the
            query's ORDER BY and exclusive resume predicate.

    Returns:
        Page pairing each candidate with its cursor and recording whether fewer
        than ``scan_limit`` rows were returned.

    Example:
        If an ordered P5 query returns three Run candidates with matching ORDER BY
        keys and its limit is ten, the page is exhausted; each candidate retains
        its own resume key for budget-aware cursor advancement.
    """
    return Page(
        candidates=candidates,
        cursors=tuple(cursor_of(candidate) for candidate in candidates),
        exhausted=len(candidates) < scan_limit,
    )
