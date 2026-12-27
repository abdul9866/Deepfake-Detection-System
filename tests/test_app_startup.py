"""Integration tests for the Streamlit application startup using AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app.py"


def test_streamlit_app_starts_without_exception() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    # Verify Home page renders its expected title
    titles = [t.value for t in at.title]
    assert any("Home" in t for t in titles)


def test_streamlit_evaluation_dashboard_handles_missing_results() -> None:
    import sys
    app_dir = str(APP_PATH.parent)
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    page_path = APP_PATH.parent / "app_pages" / "evaluation_dashboard.py"
    at = AppTest.from_file(str(page_path), default_timeout=20)
    at.run()
    assert not at.exception
