# `ml/tasks/` — Self-Contained Task Modules

Standard per-feature directory layout for new models per `AGENTS.md`. Each new task lives in `ml/tasks/<feature>/` with fixed module names:

```text
ml/tasks/<feature>/
├── README.md      # Task contract, I/O shapes, data & acceptance gates
├── arch.py        # Model architecture definition
├── teacher.py     # Online distillation / supervision interface (local only if private)
├── dataset.py     # Forkserver-safe catalog-backed Dataset
└── train.py       # Training, checkpointing, and ONNX export entry point
```

Rules:
- Never add versioned/scratch filename suffixes (`_vN`, `_clean`, `_online`) inside `ml/tasks/<feature>/`.
- Query training samples by feature via `ml/data/catalog.sqlite` (`dataset_db.py` / `ml/core/`), never by framing or queue DB.
- Keep private teacher weights/adapters local and untracked.
