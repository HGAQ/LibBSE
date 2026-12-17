# Sync ExciView from its canonical repository

[ruiyiQM/ExciView](https://github.com/ruiyiQM/ExciView) is the source of truth
for the ExciView package, tests, documentation, and data. Submit changes there
first. LibBSE vendors its releases as a squashed Git subtree under
`tools/ExciView/`. Keep the LibBSE manifest in `tools/.exciview-upstream.json`
so the subtree matches the upstream Git tree exactly.

After an upstream release, start in a clean LibBSE checkout. Set `release`
to the release tag and `canonical` to a separate ExciView checkout at that tag.
From the LibBSE root, run:

```sh
git subtree pull --prefix=tools/ExciView --squash \
  https://github.com/ruiyiQM/ExciView.git "$release"
git diff --exit-code HEAD:tools/ExciView "$(git -C "$canonical" rev-parse 'HEAD^{tree}')"
python3 tools/check_exciview_parity.py --against "$canonical" --write-manifest
python3 tools/check_exciview_parity.py --against "$canonical"
git add tools/.exciview-upstream.json
git commit -m "Update the ExciView upstream manifest"
```

If the release is pending, sync the approved commit SHA and check out the
same SHA in the canonical repository. The manifest records the intended
release tag and pins the exact commit. To verify a pin independently of the
canonical working tree, extract the Git archive for the full `commit_sha`
from `tools/.exciview-upstream.json` and compare the extracted files:

```sh
sha=$(python3 -c 'import json; print(json.load(open("tools/.exciview-upstream.json"))["commit_sha"])')
archive=$(mktemp -d)
git -C "$canonical" archive --format=tar "$sha" | tar -xf - -C "$archive"
python3 tools/check_exciview_parity.py --against "$archive"
```

The checker compares file names and SHA-256 digests, checks the version and
license, and enforces the 512,000-byte file and 4 MiB tree limits.
The LibBSE CI runs the checker on every change and exercises the NumPy-only
and full test suites, the converter, the three bundled examples and NTO analysis.
