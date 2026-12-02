
import os
import sys
import gc
import json
import numpy as np
import pandas as pd
import trimesh

# PROJECT
PROJECT_DIR = "/content/drive/MyDrive/Thesis_IGR"

CODE_DIR = os.path.join(PROJECT_DIR, "Code")

if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

os.chdir(CODE_DIR)

# Use utils/evaluate.py
from utils.evaluate import evaluate_reconstruction

# EXPERIMENT
EXP_NAME = "dfuast_shapespace"
TIMESTAMP = "2026_08_07_17_57_00"
CHECKPOINT = "20"

EXPERIMENT_DIR = os.path.join(
    PROJECT_DIR,
    "exps",
    EXP_NAME,
    TIMESTAMP
)

RECON_DIR = os.path.join(
    EXPERIMENT_DIR,
    "evaluation",
    CHECKPOINT
)

GT_DIR = os.path.join(
    EXPERIMENT_DIR,
    "ground_truth_aligned"
)

METRICS_DIR = os.path.join(
    EXPERIMENT_DIR,
    "metrics"
)

os.makedirs(METRICS_DIR, exist_ok=True)

# D-FAUST TEST SPLIT
SPLIT_FILE = os.path.join(
    CODE_DIR,
    "splits",
    "dfaust",
    "test_models.json"
)

with open(SPLIT_FILE, "r") as f:
    split = json.load(f)


samples = []

for subject, actions in split["scans"].items():
    for action, frames in actions.items():
        for frame in frames:
            samples.append({
                "subject": subject,
                "action": action,
                "frame": frame
            })


print("=" * 70)
print("D-FAUST IGR FINAL METRIC EVALUATION")
print("=" * 70)
print("Samples:", len(samples))
print("Reconstruction directory:", RECON_DIR)
print("Ground-truth directory:", GT_DIR)
print("Metrics directory:", METRICS_DIR)

# MESH LOADER
def load_as_mesh(path):

    mesh = trimesh.load(
        path,
        process=False
    )

    if isinstance(mesh, trimesh.Scene):

        meshes = [
            g for g in mesh.geometry.values()
            if isinstance(g, trimesh.Trimesh)
        ]

        if not meshes:
            raise ValueError(
                f"No mesh geometry found in:\n{path}"
            )

        mesh = trimesh.util.concatenate(meshes)

    return mesh

# CHECK ALL 10 FILES BEFORE STARTING
print("\n" + "=" * 70)
print("CHECKING INPUT FILES")
print("=" * 70)

for sample in samples:

    subject = sample["subject"]
    action = sample["action"]
    frame = sample["frame"]

    pred_path = os.path.join(
    RECON_DIR,
    f"igr_{CHECKPOINT}_{subject}_{action}_{frame}.ply"
    )
    
    gt_path = os.path.join(
        GT_DIR,
        f"{subject}_{action}_{frame}_aligned.ply"
    )

    print(
        f"{subject} | "
        f"{action} | "
        f"{frame} | "
        f"Pred: {os.path.isfile(pred_path)} | "
        f"GT: {os.path.isfile(gt_path)}"
    )

    if not os.path.isfile(pred_path):
        raise FileNotFoundError(
            f"Missing reconstruction:\n{pred_path}"
        )

    if not os.path.isfile(gt_path):
        raise FileNotFoundError(
            f"Missing aligned GT:\n{gt_path}"
        )

# EVALUATE ALL 10

all_results = []

for i, sample in enumerate(samples, start=1):

    subject = sample["subject"]
    action = sample["action"]
    frame = sample["frame"]

    print("\n")
    print("=" * 70)
    print(f"OBJECT {i}/{len(samples)}")
    print(f"Subject : {subject}")
    print(f"Action  : {action}")
    print(f"Frame   : {frame}")
    print("=" * 70)

    pred_path = os.path.join(
    RECON_DIR,
    f"igr_{CHECKPOINT}_{subject}_{action}_{frame}.ply"
    )

    gt_path = os.path.join(
        GT_DIR,
        f"{subject}_{action}_{frame}_aligned.ply"
    )

    print("\nPrediction:")
    print(pred_path)

    print("\nGround truth:")
    print(gt_path)

    # Load meshes
    pred_mesh = load_as_mesh(pred_path)
    gt_mesh = load_as_mesh(gt_path)

    print("\nReconstruction bounds:")
    print(pred_mesh.bounds)

    print("\nAligned GT bounds:")
    print(gt_mesh.bounds)

    # Metrics
    print("\nCalculating metrics...")

    results = evaluate_reconstruction(
        pred_mesh,
        gt_mesh,
        num_points=30000,
        seed=0,
        verbose=True
    )

    # Store result
    row = {
        "object": i,
        "subject": subject,
        "action": action,
        "frame": frame,

        "reconstruction": os.path.basename(pred_path),
        "ground_truth": os.path.basename(gt_path),

        "cd": results["cd"],
        "cd_pred_to_gt": results["cd_pred_to_gt"],
        "cd_gt_to_pred": results["cd_gt_to_pred"],

        "hd": results["hd"],
        "hd_pred_to_gt": results["hd_pred_to_gt"],
        "hd_gt_to_pred": results["hd_gt_to_pred"],
        "hd_p95": results["hd_p95"],

        "p2m": results["p2m"],
        "p2m_pred_to_gt": results["p2m_pred_to_gt"],
        "p2m_gt_to_pred": results["p2m_gt_to_pred"],

        "normal_consistency":
            results["normal_consistency"],

        "normal_consistency_pred_to_gt":
            results["normal_consistency_pred_to_gt"],

        "normal_consistency_gt_to_pred":
            results["normal_consistency_gt_to_pred"],
    }

    all_results.append(row)

    # Save individual JSON
    json_path = os.path.join(
        METRICS_DIR,
        f"{i:02d}_{subject}_{action}_{frame}_metrics.json"
    )

    with open(json_path, "w") as f:
        json.dump(row, f, indent=2)

    print("\nSaved individual result:")
    print(json_path)

    # Free RAM
    del pred_mesh
    del gt_mesh

    gc.collect()

# DATAFRAME
results_df = pd.DataFrame(all_results)

# SAVE PER-OBJECT RESULTS
metrics_csv = os.path.join(
    METRICS_DIR,
    "DFAUST_IGR_10_metrics.csv"
)

results_df.to_csv(
    metrics_csv,
    index=False
)

# AVERAGE METRICS
metric_columns = [
    "cd",
    "cd_pred_to_gt",
    "cd_gt_to_pred",

    "hd",
    "hd_pred_to_gt",
    "hd_gt_to_pred",
    "hd_p95",

    "p2m",
    "p2m_pred_to_gt",
    "p2m_gt_to_pred",

    "normal_consistency",
    "normal_consistency_pred_to_gt",
    "normal_consistency_gt_to_pred",
]

average_results = results_df[metric_columns].mean()

average_csv = os.path.join(
    METRICS_DIR,
    "DFAUST_IGR_10_average.csv"
)

average_results.to_csv(
    average_csv,
    header=["average"]
)

print("\n" + "=" * 70)
print("D-FAUST IGR — AVERAGE METRICS")
print("=" * 70)

print(average_results)

print("\nSaved:")
print(average_csv)

print("\n" + "=" * 70)
print("FINAL METRIC EVALUATION COMPLETE")
print("=" * 70)
