import asyncio
import logging
from datetime import datetime, timezone

import pytest

from modules.catalyst_calendar.core import calendar_engine, normalizer, sources


def _utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


def test_fomc_and_cpi_times_follow_us_dst():
    march = normalizer.parse_static_macro(now=_utc(2027, 3, 1), lookahead_days=20)
    times = {e["event_type"]: e["event_time"] for e in march}
    assert times["macro_cpi"] == _utc(2027, 3, 10, 13, 30)  # EST
    assert times["macro_fomc"] == _utc(2027, 3, 17, 18, 0)  # EDT


def test_schedule_covers_2027_without_a_december_fomc():
    assert normalizer.parse_static_macro(now=_utc(2027, 1, 1), lookahead_days=30)
    year = normalizer.parse_static_macro(now=_utc(2027, 1, 1), lookahead_days=364)
    fomc = [e["event_time"].month for e in year if e["event_type"] == "macro_fomc"]
    assert fomc == [1, 3, 4, 6, 7, 9, 11]
    assert len([e for e in year if e["event_type"] == "macro_cpi"]) == 12
    strategy = [e for e in year if e["event_type"] == "macro_other"]
    assert [e["confidence"] for e in strategy] == ["medium"]


def test_expiry_is_an_error_logged_once_a_day(caplog):
    calendar_engine._macro_warned_on = None
    with caplog.at_level(logging.WARNING, logger="catalyst_calendar"):
        for _ in range(3):
            calendar_engine._warn_macro_expiry(-1, _utc(2028, 1, 1))
        calendar_engine._warn_macro_expiry(30, _utc(2027, 12, 1))
        calendar_engine._warn_macro_expiry(200, _utc(2027, 6, 1))
    assert [r.levelno for r in caplog.records] == [logging.ERROR, logging.WARNING]


@pytest.mark.asyncio
async def test_dead_source_is_retried_after_a_day(monkeypatch):
    fetcher = sources.HttpFetcher()
    fetcher._dead_until["http://x"] = 1000.0
    monkeypatch.setattr(sources.time, "monotonic", lambda: 999.0)
    assert await fetcher.get_json("http://x") is None
    assert "skipped" in fetcher.last_error

    async def reached():
        raise asyncio.CancelledError

    monkeypatch.setattr(fetcher, "_throttle", reached)
    monkeypatch.setattr(sources.time, "monotonic", lambda: 1001.0)
    with pytest.raises(asyncio.CancelledError):
        await fetcher.get_json("http://x")


def test_bad_config_values_do_not_stop_the_loop():
    assert calendar_engine._int({"k": "soon"}, "k", 3600, 60) == 3600
    assert calendar_engine._int({"k": 0}, "k", 3600, 60) == 60
