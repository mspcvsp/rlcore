# Source provenance

The imported files come from the [DreamerRL repository](https://github.com/mspcvsp/dreamerrl)
at commit `4101a9c51ef9ebc7e616d31113389df063c00c35`. The SHA-256 values
below describe the original Git blob bytes.

| Imported file | Original source path | Git blob ID | Original SHA-256 | License and changes |
|---|---|---|---|---|
| `LICENSE` | `LICENSE` | `122279a5ce1bf6c2a6bf6174a4d2337a4a10819c` | `a83fdaec2c63991b5183b5e20b4271cd51aa7371844ed349012e5025f08f9f79` | MIT. Copied byte for byte, including Sean McCarty's 2026 copyright notice. |
| `src/rlcore/seed.py` | `dreamerrl/utils/seed.py` | `630376f08a6d55a9e91476efed728d3ae7643199` | `2e4ec753c2b584531b82556fdb267149596b5ce17e48377c052a6b07221f5a02` | MIT. Removed the historical path comment, clarified the docstring, and annotated the return type. Seeding calls are preserved. |

`dreamerrl/logging/jsonl_logger.py` (blob
`932329478368441fb1f7a54ec6ba7d7e9d38a5d1`) was reviewed. Its extraction is
deferred until a runner needs it. The GAE implementation and standalone tests
are new code.
