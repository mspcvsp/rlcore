# Phase 0 verification

This record covers the installed Linux ARM64 CPU profile with CPython 3.10.19,
uv 0.13.9, PyTorch 2.9.1+cpu, NumPy 1.26.4, and pytest 9.2.0. GPU and other
platforms were outside the test matrix.

## Executed checks

- `uv lock --check` and `uv sync --locked` resolved and installed the locked
  profile. A second environment installed dependencies from the same lock
  with `uv sync --locked --no-install-project`.
- The RLCore source environment passed all 27 CPU tests with
  `uv run --locked pytest -q`.
- `uv build --wheel` built `rlcore-0.1.0-py3-none-any.whl`. The wheel contained
  the three expected Python files, which matched the sources byte for byte,
  and the unmodified MIT license. Its metadata declared NumPy and Torch.
  The installed Torch metadata requires NetworkX transitively.
- In a separate directory under `/tmp`, only the project metadata, lock,
  and test files were copied. The locked dependencies were installed first.
  `uv pip install --no-deps` then installed the exact wheel. The dependency
  check passed and all 27 CPU tests passed again using isolated Python and
  pytest's importlib mode. The package imported from that environment's
  site-packages, `dreamerrl` was unavailable, and neither source checkout was
  on `sys.path`. Importing the top-level package left NumPy and Torch unloaded.
- The historical truncation regression returned advantage 8 from the real
  final value of 10, with a following reset value of 100 and advantage of
  50. Changing the next episode's advantage to −50 still returned 8. The
  retired recurrence would yield `1 + 0.9 × 100 − 2 + 0.9 × 0.8 × 50 = 125`
  in the original case before normalization.

| Artifact | SHA-256 |
|---|---|
| `uv.lock` | `a83575facf8962285bdcab3d0b2bf3217f46a33b78a4c75a9ffb45e44574fe7f` |
| Tested wheel | `9853c404c11718879646876597a1158396a8a124d076c1220566b52ea51a8fc7` |

## Source repository checks

The source checkout was `/home/mspcvsp/Documents/dreamerrl`, with Git directory
`/home/mspcvsp/Documents/dreamerrl/.git`. Its before and after integrity records
matched, including the complete refs list, working-tree status, worktree
registry, Git index entries, and a fingerprint of the local Git configuration.

| Protected item | Verified identity |
|---|---|
| Source `main` | `4101a9c51ef9ebc7e616d31113389df063c00c35` |
| Publication snapshot | `1788ef4e313c0abbde684604b1d5214de0a8fc4c` |
| Current publication tip | `2444d37fbde3b4e82f5b2cfdc04bed6165ce390f` |
| `cage2_baseline_v1` tag object | `bab6727939e0d237de5566fa782e89f73c82b5aa` |
| Baseline commit | `1adc2a0c68f2ce9b361c36a9ac30dddc67f23012` |
| Historical lock SHA-256 | `45b6f78568e96dec19be2eb9a54579f07a92c653393ae91e0fcdefadf4e056b4` |
| Local update-1 checkpoint SHA-256 | `94f378899c0422e0af2db2e07cbb13eab9b27a1448cfbe2deb955617c0e5d2ff` |

The publication snapshot is an ancestor of the current branch tip. The
historical lock and the 33,792,609-byte local checkpoint match the tracked
reproducibility manifest. The checkpoint was hashed as bytes. The independent
backup's bytes were outside this verification.
