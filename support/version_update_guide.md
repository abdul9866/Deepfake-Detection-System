# Version Update Guide

1. Back up your local `configs/*.yaml`, `models/checkpoints/`, `models/calibration/`, and `reports/` folders.
2. Pull the new release tag from your private GitHub repository or extract the new release ZIP into a fresh directory.
3. Re-install any updated dependencies: `pip install -r requirements.txt`.
4. Copy back your backed-up checkpoints and calibration JSON (and merge any custom edits into the new `configs/*.yaml`).
5. Run `python -m pytest -v` to confirm compatibility.
6. Review `support/changelog.md` for breaking changes or new experiment options.
