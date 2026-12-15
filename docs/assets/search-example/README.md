# Search example results

Made by `examples/search_outcomes.py` (see [docs/pass-fail-outcomes.md](../../pass-fail-outcomes.md)) from
SciFact, Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020,
release archive `data.tar.gz` (SHA-256 `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be`),
licensed CC BY-NC 2.0. Only claim IDs, hit or miss outcomes, derived metadata and
tool outputs are kept here; claim texts are left out.

| File | Contents |
| --- | --- |
| `metadata.csv` | Per-claim columns fixed before either change was run |
| `<change>/outcomes.csv` | Hit or miss in the top 10 for baseline and candidate |
| `<change>/report.md` | `prediction-diff import` summary |
| `<change>/slices.json` | `prediction-diff slices` result |
| `<change>/discover.json` | `prediction-diff discover` result, example texts removed |
