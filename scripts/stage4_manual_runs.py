import json, sys, time
sys.path.insert(0, 'scripts')
from run_stage4_matrix import _cora_cfg, _write_cfg
from qgraph.training.runner import run_experiment

JOBS = [
    ('ms_h0',          42, 16,  'concat', 'h0',        True),
    ('ms_h0',          43, 16,  'concat', 'h0',        True),
    ('pmatched_ctrl',  42, 32,  'concat', None,        False),  # basic_qgcn h=32
    ('basic_qgcn',     43, 16,  'concat', None,        False),
    ('ms_h0_h1',       42, 16,  'concat', 'h0_h1',     True),
    ('ms_h0_h1_h2',    42, 16,  'concat', 'h0_h1_h2',  True),
    ('ms_h0_hg',       42, 16,  'concat', 'h0_hg',     True),
]

for tag, seed, h, fusion, _short, is_ms in JOBS:
    name_key = f"manual_m4_cora_{tag}_s{seed}"
    if is_ms:
        cfg = _cora_cfg(tag, tag.split('ms_')[-1].split('_')[0].split('h'), fusion, h, seed)
        # the tag is e.g. "ms_h0" so _short is "h0"; full scales = (h0,)
        # but we need to be careful: _cora_cfg expects scales tuple/list
        # We can construct manually:
        from run_stage4_matrix import QBACKEND_V1
        scales = tuple([_short]) if '_' not in _short else tuple(_short.split('_'))
        cfg = {
            "_filename": name_key,
            "seed": seed,
            "device": "cpu",
            "dataset": {"name": "cora", "task": "node_classification",
                        "root": "data/raw", "split_seed": 42},
            "model": {"type": "multiscale_qgcn", "hidden_dim": h,
                      "scales": list(scales), "scale_dim": 8, "fusion": fusion},
            "quantum": dict(QBACKEND_V1),
            "training": {"epochs": 40, "learning_rate": 0.05,
                         "weight_decay": 5.0e-4, "patience": 15,
                         "optimizer": "adam"},
            "experiment": {"name": name_key, "output_dir": "experiments/multiscale"},
        }
    else:
        cfg = _cora_cfg(tag, None, fusion, h, seed)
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
print("STAGE4 MANUAL RUNS COMPLETE", flush=True)
