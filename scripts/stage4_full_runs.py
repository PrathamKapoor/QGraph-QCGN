import time
import sys
sys.path.insert(0, 'scripts')
from run_stage4_matrix import _cora_cfg, _write_cfg
from qgraph.training.runner import run_experiment

for tag, seed, fusion in [("ms_full", 42, "concat"), ("ms_full", 43, "concat"),
                          ("ms_full_mean", 42, "mean")]:
    name_key = f"manual_m4_cora_{tag}_s{seed}"
    cfg = _cora_cfg(tag, ("h0","h1","h2","hg"), fusion, 16, seed)
    cfg["_filename"] = name_key
    cfg["experiment"]["name"] = name_key
    path, _ = _write_cfg(cfg)
    print(f"start {name_key}", flush=True)
    t0 = time.time()
    try:
        rd = run_experiment(path)
        print(f"  done {name_key} -> {rd} ({time.time()-t0:.0f}s)", flush=True)
    except Exception as e:
        print(f"  FAILED {name_key}: {e}", flush=True)
print("FULL RUNS COMPLETE", flush=True)
