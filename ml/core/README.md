# `ml/core/` — Shared Training Core

Reusable training building blocks shared across `ml/tasks/<feature>/` per `AGENTS.md`:

- **Unified Catalog SDK**: feature-based queries over `ml/data/catalog.sqlite` (gradually migrated from `ml/train/dataset_db.py`).
- **Lazy Datasets**: forkserver-safe PyTorch `Dataset` helpers (lazy handles in `__getitem__`, zero open SQLite/memmap handles in `__getstate__`, `len(pickle.dumps(ds)) < 20_000_000`).
- **Shared Losses & Export**: common pixel/perceptual/boundary losses, EMA helpers, ONNX export and parity/latency verification.

Existing active trainers remain in `ml/train/` until migrated; place all new shared training utilities here rather than adding flat files to `ml/train/`.
