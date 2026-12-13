"""Offline regression tests ensuring sherlock() closes sessions and executors."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from sherlock_project import sherlock as sherlock_mod
from sherlock_project.notify import QueryNotify
from sherlock_project.result import QueryStatus


class _SpyUnderlyingSession:
    def __init__(self, events):
        self.events = events
        self.closed = False

    def __enter__(self):
        self.events.append("underlying.enter")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        self.closed = True
        self.events.append("underlying.close")


class _SpyFuturesSession:
    def __init__(self, events, max_workers, session):
        self.events = events
        self.max_workers = max_workers
        self.session = session
        self.closed = False

    def __enter__(self):
        self.events.append("futures.enter")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def head(self, **kwargs):
        future = Future()
        future.set_result(
            SimpleNamespace(status_code=200, text="", elapsed=0.01, encoding="utf-8")
        )
        return future

    get = head

    def close(self):
        self.closed = True
        self.events.append("futures.close")


def _sample_site_data(**extra):
    info = {
        "urlMain": "https://example.com",
        "url": "https://example.com/{}",
        "errorType": "status_code",
        "errorCode": 404,
        "username_claimed": "alice",
    }
    info.update(extra)
    return {"Example": info}


def _patch_sessions(monkeypatch, futures_factory=None):
    events = []
    created = {}

    def fake_session():
        s = _SpyUnderlyingSession(events)
        created["underlying"] = s
        return s

    def fake_futures_session(max_workers, session):
        if futures_factory is not None:
            return futures_factory(events, max_workers, session)
        fs = _SpyFuturesSession(events, max_workers=max_workers, session=session)
        created["futures"] = fs
        return fs

    monkeypatch.setattr(sherlock_mod.requests, "session", fake_session)
    monkeypatch.setattr(sherlock_mod, "SherlockFuturesSession", fake_futures_session)
    return events, created


def test_sherlock_closes_sessions_on_success(monkeypatch):
    events, created = _patch_sessions(monkeypatch)

    results = sherlock_mod.sherlock(
        username="alice",
        site_data=_sample_site_data(),
        query_notify=QueryNotify(),
    )

    assert results["Example"]["status"].status is QueryStatus.CLAIMED
    assert created["futures"].session is created["underlying"]
    assert created["futures"].closed is True
    assert created["underlying"].closed is True
    assert events == [
        "underlying.enter",
        "futures.enter",
        "futures.close",
        "underlying.close",
    ]


def test_sherlock_closes_sessions_on_exception(monkeypatch):
    events, created = _patch_sessions(monkeypatch)

    with pytest.raises(RuntimeError, match="Unsupported request_method"):
        sherlock_mod.sherlock(
            username="alice",
            site_data=_sample_site_data(request_method="DELETE"),
            query_notify=QueryNotify(),
        )

    assert created["futures"].closed is True
    assert created["underlying"].closed is True
    assert events == [
        "underlying.enter",
        "futures.enter",
        "futures.close",
        "underlying.close",
    ]


def test_sherlock_closes_underlying_session_if_futures_init_fails(monkeypatch):
    def failing_futures_session(events, max_workers, session):
        raise ValueError("max_workers must be greater than 0")

    events, created = _patch_sessions(
        monkeypatch, futures_factory=failing_futures_session
    )

    with pytest.raises(ValueError, match="max_workers must be greater than 0"):
        sherlock_mod.sherlock(
            username="alice",
            site_data={},
            query_notify=QueryNotify(),
        )

    assert created["underlying"].closed is True
    assert events == ["underlying.enter", "underlying.close"]
