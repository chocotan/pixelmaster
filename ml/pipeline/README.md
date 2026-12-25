# `ml/pipeline/` — Data Catalog, QC & Prompt Factory

Shared data-engineering tools for the unified Catalog v2 architecture (`AGENTS.md`):

- **Catalog Management**: building, syncing, and auditing `ml/data/catalog.sqlite` (public real portraits + synthetic 2K feature pools, with SHA-256 leakage firewall).
- **Visual Dataset Browser**: local inspection, tagging, and quarantine UI (`dataset_browser.py` on `http://127.0.0.1:8765`).
- **Sampling QC & Contact Sheets**: automated resolution, face-detection, blur, leakage, and contact-sheet checks (`comfy_qc_sampler.py`).
- **Production Queue & Prompt Recipes**: decoupled async synthesis queue (`ml/data/comfy_queue/queue.sqlite`) and validated prompt recipes.

Existing active pipeline scripts remain in `ml/scripts/` until migrated; place new shared pipeline modules here.
