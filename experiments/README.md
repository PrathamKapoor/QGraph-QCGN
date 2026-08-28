# experiments/

Run artifacts land here as `<UTC-timestamp>_<experiment-name>/`, each containing the
resolved `config.yaml`, per-epoch `history.csv`, best-validation `checkpoint.pt`, and
`summary.json` (test metrics, resource report, timings). Everything in this directory is
regenerable from configs + seed; payloads are gitignored on purpose. See
docs/experiments.md for interpretation guidance.
