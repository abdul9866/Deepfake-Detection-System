# Customer Delivery Checklist

Use this checklist before delivering a private GitHub copy or release ZIP (`v1.0.0`, `v1.1.0`, etc.):

- [ ] Run full test suite (`python -m pytest -v`) and confirm tests pass.
- [ ] Confirm **no restricted datasets** exist under `data/raw/` or `data/processed/`.
- [ ] Confirm **no `.env` file**, API keys, tokens, or personal credentials are included.
- [ ] Confirm **no temporary files**, caches (`__pycache__`, `.pytest_cache`), or large smoke-test artifacts are included.
- [ ] Confirm third-party dataset and pretrained weight licenses are respected before bundling any weights.
- [ ] Verify `support/changelog.md` matches the release version in `pyproject.toml`.
- [ ] For **private GitHub delivery**: create a dedicated private repository per customer group, push the clean release tag (do not expose master repo credentials or commit history containing dev notes).
- [ ] For **ZIP delivery**: run `python scripts/package_release.py --version v1.0.0`, inspect the generated ZIP contents, and share release notes alongside `docs/installation_guide.md`.
- [ ] Remind recipients to review `support/support_policy.md` and follow their institution's academic disclosure rules.
