"""Business-day calendars, movable institutional holidays, and date-rolling rules."""

from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from typing import Iterable

from yubi_bond_engine.models import BusinessDayConvention, HolidayCalendarName

# Fixed-date holidays (month, day). Lunar/variable local holidays (e.g. Diwali/Eid)
# can be injected per MarketSnapshot via `extra_holidays`.
_FIXED_HOLIDAYS: dict[HolidayCalendarName, set[tuple[int, int]]] = {
    HolidayCalendarName.NONE: set(),
    HolidayCalendarName.WEEKEND_ONLY: set(),
    HolidayCalendarName.IN_MUMBAI: {
        (1, 26),   # Republic Day
        (5, 1),    # Maharashtra Day
        (8, 15),   # Independence Day
        (10, 2),   # Gandhi Jayanti
        (12, 25),  # Christmas
    },
    HolidayCalendarName.US_NYSE: {
        (1, 1),    # New Year's Day
        (6, 19),   # Juneteenth
        (7, 4),    # Independence Day
        (12, 25),  # Christmas
    },
    HolidayCalendarName.TARGET: {
        (1, 1),    # New Year's Day
        (5, 1),    # Labour Day
        (12, 25),  # Christmas
        (12, 26),  # Boxing Day
    },
}


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm (Computus) for Western Easter Sunday."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, nth: int) -> date:
    """Return the `nth` (1-indexed) occurrence of `weekday` (0=Mon..6=Sun) in `month`."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (nth - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of `weekday` in `month`."""
    nxt_month = date(year + (month // 12), (month % 12) + 1, 1)
    last = nxt_month - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _us_observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=256)
def _year_movable_holidays(name: HolidayCalendarName, year: int) -> frozenset[date]:
    if name == HolidayCalendarName.US_NYSE:
        easter = _easter_sunday(year)
        return frozenset({
            _us_observed(date(year, 1, 1)),
            _nth_weekday(year, 1, 0, 3),   # MLK Jr. Day
            _nth_weekday(year, 2, 0, 3),   # Presidents' Day
            easter - timedelta(days=2),    # Good Friday
            _last_weekday(year, 5, 0),     # Memorial Day
            _us_observed(date(year, 6, 19)),
            _us_observed(date(year, 7, 4)),
            _nth_weekday(year, 9, 0, 1),   # Labor Day
            _nth_weekday(year, 11, 3, 4),  # Thanksgiving
            _us_observed(date(year, 12, 25)),
        })
    if name == HolidayCalendarName.TARGET:
        easter = _easter_sunday(year)
        return frozenset({
            easter - timedelta(days=2),    # Good Friday
            easter + timedelta(days=1),    # Easter Monday
        })
    return frozenset()


class BusinessCalendar:
    """Evaluates business days and applies institutional roll conventions."""

    def __init__(
        self,
        name: HolidayCalendarName = HolidayCalendarName.WEEKEND_ONLY,
        extra_holidays: Iterable[date] = (),
    ) -> None:
        self.name = name
        self.fixed_md = _FIXED_HOLIDAYS[name]
        self.extra_holidays = frozenset(extra_holidays)

    def is_business_day(self, d: date) -> bool:
        """Return True when `d` is neither a weekend nor a calendar/custom holiday."""
        if self.name == HolidayCalendarName.NONE:
            return True
        if d.weekday() >= 5:
            return False
        if (d.month, d.day) in self.fixed_md:
            return False
        if d in _year_movable_holidays(self.name, d.year):
            return False
        return d not in self.extra_holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Roll `d` onto a valid business day according to `convention`."""
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            return self._step_until_business_day(d, step=1)

        if convention == BusinessDayConvention.PRECEDING:
            return self._step_until_business_day(d, step=-1)

        # MODIFIED_FOLLOWING: move forward unless crossing a calendar month boundary
        rolled = self._step_until_business_day(d, step=1)
        if rolled.month != d.month:
            return self._step_until_business_day(d, step=-1)
        return rolled

    def advance_business_days(self, d: date, offset: int) -> date:
        """Move `offset` business days forward (>0) or backward (<0) from `d`."""
        if offset == 0:
            return d
        step = 1 if offset > 0 else -1
        remaining = abs(offset)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def _step_until_business_day(self, d: date, step: int) -> date:
        cur = d
        while not self.is_business_day(cur):
            cur += timedelta(days=step)
        return cur
