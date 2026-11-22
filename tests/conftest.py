"""Shared test helpers: a fake HTTP session so no test touches the network by default."""
import os

import matplotlib

matplotlib.use("Agg")  # headless backend for the FITS viewer tests

import pytest


class FakeResponse:
    def __init__(self, text="", json_data=None, content=b"", status=200):
        self.text = text
        self._json = json_data
        self._content = content
        self.status_code = status

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=8192):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i:i + chunk_size]


class FakeSession:
    """Records every GET and answers from handler(url, params) -> FakeResponse."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def get(self, url, params=None, **kwargs):
        self.calls.append((url, params))
        return self.handler(url, params)


def pytest_addoption(parser):
    parser.addoption("--run-live", action="store_true", default=False,
                     help="run tests that hit real IRSA / JPL services")
    parser.addoption("--run-sim", action="store_true", default=False,
                     help="run tests against the ASCOM Alpaca Simulators on localhost:32323")


def pytest_configure(config):
    config.addinivalue_line("markers", "live: hits real network services (opt in with --run-live)")
    config.addinivalue_line("markers", "simulator: drives the local ASCOM Alpaca Simulators (opt in with --run-sim)")


def pytest_collection_modifyitems(config, items):
    run_live = config.getoption("--run-live") or os.getenv("ASTEROID_LIVE_TESTS") == "1"
    run_sim = config.getoption("--run-sim") or os.getenv("ASTEROID_SIM_TESTS") == "1"
    skip_live = pytest.mark.skip(reason="live network test; use --run-live")
    skip_sim = pytest.mark.skip(reason="needs the ASCOM Alpaca Simulators running; use --run-sim")
    for item in items:
        if "live" in item.keywords and not run_live:
            item.add_marker(skip_live)
        if "simulator" in item.keywords and not run_sim:
            item.add_marker(skip_sim)
