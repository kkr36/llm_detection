import os
import re
import pandas as pd
from pathlib import Path
import numpy as np
from model_inference import get_preds_xy
from collections import defaultdict
from model_helper import *

from prepare_metrics import *
from estimator import BBE_estimator
import torch


PREDS_BASE = "/share/garg/arxiv_kaggle/predictions"

def save_preds(path, pos_probs, unlabeled_probs, unlabeled_targets):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, pos_probs=pos_probs, unlabeled_probs=unlabeled_probs, unlabeled_targets=unlabeled_targets)

def update_dict(metrics_dict, metric, point, lowers, uppers):
    metrics_dict[metric] = point
    for ci in uppers:
        assert(ci in lowers)
        metrics_dict[f'{metric}_l_{ci}'] = lowers[ci]
        metrics_dict[f'{metric}_u_{ci}'] = uppers[ci]

def get_metrics(preds_p, preds_u, u_targets, test_cis, n_bootstrap):

    preds_up_list, preds_un_list = [], []

    for i in range(len(preds_u)):
        preds_up = preds_u[i][u_targets[i]==0][:,0]
        preds_un = preds_u[i][u_targets[i]==1][:,0]

        preds_up_list.append(preds_up)
        preds_un_list.append(preds_un)

    metrics_dict = {}

    print('calculating metrics')

    update_dict(metrics_dict, "auc", *bootstrap_metric(auc_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "pos_prob", *bootstrap_metric(pos_prob_fn, preds_un_list, preds_up_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "neg_prob", *bootstrap_metric(neg_prob_fn, preds_un_list, preds_up_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "avg_pos_neg_prob", *bootstrap_metric(avg_prob_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "tpr", *bootstrap_metric(tpr_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "fnr", *bootstrap_metric(fnr_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "tnr", *bootstrap_metric(tnr_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "fpr", *bootstrap_metric(fpr_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "plugin", *bootstrap_metric(plugin_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "plugin-int", *bootstrap_metric(plugin_int_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "entropy", *bootstrap_metric(binary_entropy_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "entropy_pos", *bootstrap_metric(binary_entropy_pos_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "entropy_neg", *bootstrap_metric(binary_entropy_neg_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "bce", *bootstrap_metric(balanced_cross_entropy_fn, preds_up_list, preds_un_list, n_bootstrap=n_bootstrap, cis=test_cis))
    update_dict(metrics_dict, "bbe", *bootstrap_metric_bbe(BBE_estimator, preds_p, preds_u, u_targets, n_bootstrap=n_bootstrap, cis=test_cis))

    return metrics_dict


# SWITCHES
entrance_path = "logging_accuracy_xy"
sentence = True
clean = True
epochs = 3
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
seeds = [0, 1, 2, 3, 4][:3][:2]
test_alpha = 0.5
test_cis = [.9, .95, .99]

n_max_sents = 15000
n_human_sents = 5000
steps = list(range(0, n_max_sents + 1, 2500))

already_trained = {(0,0)} # can't train a model on nothing
for s in steps:
    already_trained.add((15000, s))
    already_trained.add((s, 15000))

# 1. Perimeter: one of n_x, n_z is 0 or 15000 — excluding already trained.
#    Process n_x=0 row first, then n_z=0 column (skipping (0,0) duplicate).
perimeter = [(0, nz) for nz in steps if (0, nz) not in already_trained]
perimeter += [(nx, 0) for nx in steps if nx != 0 and (nx, 0) not in already_trained]

# 2. Middle row/col: n_x=7500 or n_z=7500 — excluding perimeter and already trained.
middle = [(nx, nz) for nx in steps for nz in steps
            if (nx == 7500 or nz == 7500)
            and (nx, nz) not in already_trained
            and nx != 0 and nz != 0]  # (0,7500) and (7500,0) already in perimeter

# 3. Interior: remaining untrained pairs (neither edge nor middle cross).
interior_vals = [2500, 5000, 10000, 12500]
interior = [(nx, nz) for nx in interior_vals for nz in interior_vals
            if (nx, nz) not in already_trained]

all = []
all += perimeter
# all += middle
# all += interior

# Mirror the experiment structure from run_arxiv_xz_counts.py.
# Each config carries fixed_prompt so the plot script knows which axis varies.
configs = [
    {
        "train_method": "TEDn",
        "train_alpha": 0,
        "flip": True,
        "fixed_prompt": fixed_prompt,
        "n_x_sents": n_x_sents,
        "n_z_sents": n_z_sents,
        "llm": f"xz_nx{n_x_sents}_nz{n_z_sents}_nh{n_human_sents}",
    }
    for fixed_prompt, n_x_sents, n_z_sents in (
        # [("Z", n_vary, n_max_sents) for n_vary in steps if n_vary != n_max_sents] + 
        # [("X", n_max_sents, n_vary) for n_vary in steps]
        [("Z", a, b) for (a,b) in all] + 
        [("X", a, b) for (a,b) in all]
    )
] 

# import pdb; pdb.set_trace()
# + 
# [
#     {
#         "train_method": "PN",
#         "train_alpha": 0,
#         "flip": False,
#         "fixed_prompt": fixed_prompt,
#         "n_x_sents": n_x_sents,
#         "n_z_sents": n_z_sents,
#         "llm": f"xz_nx{n_x_sents}_nz{n_z_sents}_nh{n_human_sents}",
#     }
#     for fixed_prompt, n_x_sents, n_z_sents in (
#         [("Z", n_vary, n_max_sents) for n_vary in steps if n_vary != n_max_sents]
#     )
# ]

### LOGIC ###

suffix = "_perimeter" if all == perimeter else "_middle" if all == middle else "_interior" if all == interior else ""

print("suffix is", suffix)

output_csv = f"logging_accuracy_xz_counts{suffix}.csv"

if os.path.exists(output_csv):
    metrics_df = pd.read_csv(output_csv)
else:
    metrics_df = pd.DataFrame()

run_id = len(metrics_df)

for cfg in configs:
    train_method = cfg["train_method"]
    train_alpha  = cfg["train_alpha"]
    flip         = cfg["flip"]
    llm          = cfg["llm"]
    n_x_sents    = cfg["n_x_sents"]
    n_z_sents    = cfg["n_z_sents"]
    fixed_prompt = cfg["fixed_prompt"]

    nets = {}
    model_path = None
    for seed in seeds:
        alpha_dir = Path(f"{entrance_path}/xz_counts/{llm}/{seed}/xy_{epochs}")
        pts = [p for p in alpha_dir.iterdir()
               if p.is_file() and p.name.lower().endswith(".pt") and train_method in p.name]
        assert len(pts) == 1, f"Expected 1 .pt for {train_method} seed {seed}, found {len(pts)} in {alpha_dir}"
        model_path = pts[0]

        net = get_model("DistilBert")
        state_dict = torch.load(model_path, map_location=device)
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        net.load_state_dict(state_dict)
        net.eval()
        net.to(device)
        nets[seed] = net

    eval_cols = ["rewrite_X", "rewrite_Z"]
    print(cfg, eval_cols)

    for eval_llm_col in eval_cols:
        print(f"Evaluating {train_method} llm={llm} (flip={flip}, train_alpha={train_alpha}) "
              f"on eval_col={eval_llm_col} across {len(nets)} seeds")

        preds_p_list, preds_u_list, u_targets_list = [], [], []
        for seed, net in nets.items():
            pos_probs, unlabeled_probs, unlabeled_targets = get_preds_xy(
                net, device, test_alpha, flip, seed, sentence, clean, eval_llm_col)
            save_preds(
                f"{PREDS_BASE}/xz_counts/{train_method}/{llm}/{eval_llm_col}/seed_{seed}.npz",
                pos_probs, unlabeled_probs, unlabeled_targets,
            )
            preds_p_list.append(pos_probs)
            preds_u_list.append(unlabeled_probs)
            u_targets_list.append(unlabeled_targets)

        info = {
            "learning_method": train_method,
            "data_type": "xy",
            "train_llm": llm,
            "eval_llm": eval_llm_col,
            "train_alpha": train_alpha,
            "test_alpha": test_alpha,
            "flip": flip,
            "clean": clean,
            "sentence": sentence,
            "epochs": epochs,
            "fixed_prompt": fixed_prompt,
            "num_X": n_x_sents,
            "num_Z": n_z_sents,
            "num_H": n_human_sents,
            "model_dir": str(alpha_dir),
            "run_id": run_id,
        }

        metrics = get_metrics(preds_p_list, preds_u_list, u_targets_list, test_cis=test_cis, n_bootstrap=2500)

        row = {}
        row.update(info)
        row.update(metrics)

        metrics_df = pd.concat([metrics_df, pd.DataFrame([row])], ignore_index=True)
        metrics_df.to_csv(output_csv, index=False)

        run_id += 1
