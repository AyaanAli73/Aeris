"""Deliberate GUI launch entry point for `python -m aeris.ui`."""

from aeris.ui.dashboard import run_dashboard

if __name__ == "__main__":
    raise SystemExit(run_dashboard())
