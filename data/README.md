# Data

`data/raw/` holds framework-managed dataset caches (populated by
`python -m qgraph.training.cli prepare-data`). `data/processed/` is reserved for future
preprocessing outputs. Both directories ship empty (only `.gitkeep`) and their contents
are gitignored: every real dataset is re-downloadable from its canonical source, so no
payloads are committed.

- `cora`: Planetoid citation network (node classification, public split)
- `mutag`: TUDataset molecular graphs (graph classification, seeded holdout split)

Synthetic test data lives only in memory at test time; nothing synthetic is written here.
