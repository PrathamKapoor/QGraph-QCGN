# scripts/

Operational shell helpers live here. Prefer the package CLIs:

```bash
python -m qgraph.training.cli prepare-data
python -m qgraph.training.cli experiment <config.yaml>
```

(No OS-specific wrapper scripts yet — the CLI above covers current needs. Add wrappers
here only when a repeated multi-step workflow appears.)
