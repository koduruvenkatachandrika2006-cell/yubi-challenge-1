"""Business-day calendars and date-rolling conventions."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Iterable

from yubi_bond_engine.models import BusinessDayConvention, HolidayCalendarName

# Representative fixed institutional holidays (month, day) plus exact multi-year dates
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
        """Return True when `d` is neither a weekend (if applicable) nor a holiday."""
        if self.name == HolidayCalendarName.NONE:
            return True
        if d.weekday() >= 5:
            return False
        if (d.month, d.day) in self.fixed_md:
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
