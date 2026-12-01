# Tag generation benchmark

Standard-library-only library for scoring a generated tag set against
hand-authored tags: what "match" means, the trivial baselines a smarter
approach has to beat, and a reproducible train/held-out split. It makes no model
calls and opens no sockets.

Layout mirrors `benchmarks/retrieval`:

| file | contents |
| --- | --- |
| `tagmetrics/corpus.py` | archive loading, tag normalisation, opaque stable ids, characterisation |
| `tagmetrics/metrics.py` | exact, micro and macro, frequency-weighted, soft-match and similarity measures, plus per-bucket recall |
| `tagmetrics/splits.py` | seeded deterministic split and coverage diagnostics |
| `tagmetrics/baselines.py` | empty, frequency prior, text nearest neighbour, random |

Each measure documents in place what it is for and what it will happily get
wrong; read `metrics.py` before quoting a number. The weighted and exact
measures in particular flatter a vocabulary-bound generator, which is why they
are reported next to singleton and novel recall rather than instead of them.

The library never decides where an archive lives: callers pass a path to
`load_archive`. Nothing under `output/` is committed.

## Tests

Tests use invented fixtures only, so no archive and no run output are required:

```bash
pytest tests/integration/test_tagmetrics.py
```
