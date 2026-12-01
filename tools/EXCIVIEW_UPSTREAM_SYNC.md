# Sync ExciView from its canonical repository

[ruiyiQM/ExciView](https://github.com/ruiyiQM/ExciView) is the source of truth
for the ExciView package, tests, documentation, and data. Submit changes there
first. LibBSE vendors its releases as a squashed Git subtree under
`tools/ExciView/`. The only LibBSE file in that directory is
`.exciview-upstream.json`.

After an upstream release, start in a clean LibBSE checkout. Set `release`
to the release tag and `canonical` to a separate ExciView checkout at that tag.
From the LibBSE root, run:

```sh
git subtree pull --prefix=tools/ExciView --squash \
  https://github.com/ruiyiQM/ExciView.git "$release"
python3 tools/check_exciview_parity.py --against "$canonical" --write-manifest
python3 tools/check_exciview_parity.py --against "$canonical"
git add tools/ExciView/.exciview-upstream.json
git commit -m "Update the ExciView upstream manifest"
```

If the release is pending, sync the approved commit SHA and check out the
same SHA in the canonical repository. The manifest records the intended
release tag and pins the exact commit. The checker compares file names and
SHA-256 digests, checks version and license, and enforces the size limits.
The LibBSE CI runs the checker on every change and exercises the NumPy-only
converter and the three bundled examples.
