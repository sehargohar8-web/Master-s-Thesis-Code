
import os
import json
import argparse
import numpy as np
import trimesh


def load_as_mesh(path):
    mesh = trimesh.load(path, process=False)

    if isinstance(mesh, trimesh.Scene):
        meshes = [
            g for g in mesh.geometry.values()
            if isinstance(g, trimesh.Trimesh)
        ]

        if not meshes:
            raise ValueError(f"No mesh geometry found in: {path}")

        mesh = trimesh.util.concatenate(meshes)

    return mesh


def main():

    parser = argparse.ArgumentParser(
        description="Prepare aligned D-FAUST GT meshes for evaluation."
    )

    parser.add_argument(
        "--expname",
        default="dfuast_shapespace"
    )

    parser.add_argument(
        "--timestamp",
        default="2026_08_07_17_57_00"
    )

    args = parser.parse_args()

    project_dir = "/content/drive/MyDrive/Thesis_IGR"

    split_file = os.path.join(
        project_dir,
        "Code",
        "splits",
        "dfaust",
        "test_models.json"
    )

    scan_base = os.path.join(
        project_dir,
        "Datasets",
        "D-FAUST",
        "scans"
    )

    processed_base = os.path.join(
        project_dir,
        "Datasets",
        "dfaust_processed"
    )

    experiment_dir = os.path.join(
        project_dir,
        "exps",
        args.expname,
        args.timestamp
    )

    gt_output_dir = os.path.join(
        experiment_dir,
        "ground_truth_aligned"
    )

    os.makedirs(gt_output_dir, exist_ok=True)

    with open(split_file, "r") as f:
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
    print("D-FAUST GT PREPARATION")
    print("=" * 70)
    print("Test samples:", len(samples))
    print("Output:", gt_output_dir)

    for i, sample in enumerate(samples, start=1):

        subject = sample["subject"]
        action = sample["action"]
        frame = sample["frame"]

        print("\n" + "=" * 70)
        print(f"{i}/{len(samples)}")
        print("Subject:", subject)
        print("Action :", action)
        print("Frame  :", frame)
        print("=" * 70)

        raw_scan_path = os.path.join(
            scan_base,
            subject,
            action,
            frame + ".ply"
        )

        normalization_path = os.path.join(
            processed_base,
            subject,
            action,
            frame + "_normalization.npy"
        )

        output_path = os.path.join(
            gt_output_dir,
            f"{subject}_{action}_{frame}_aligned.ply"
        )

        print("Raw scan:", raw_scan_path)
        print("Normalization:", normalization_path)
        print("Output:", output_path)

        if not os.path.isfile(raw_scan_path):
            raise FileNotFoundError(
                f"Missing raw D-FAUST scan:\n{raw_scan_path}"
            )

        if not os.path.isfile(normalization_path):
            raise FileNotFoundError(
                f"Missing normalization file:\n{normalization_path}"
            )

        if os.path.isfile(output_path):
            print("Already exists -> skipping.")
            continue

        normalization = np.load(
            normalization_path,
            allow_pickle=True
        ).item()

        center = np.asarray(
            normalization["center"],
            dtype=np.float64
        )

        scale = float(normalization["scale"])

        print("Center:", center)
        print("Scale :", scale)

        gt_mesh = load_as_mesh(raw_scan_path)

        gt_aligned = gt_mesh.copy()

        gt_aligned.vertices = (
            gt_aligned.vertices - center
        ) / scale

        gt_aligned.export(output_path)

        print("Saved aligned GT mesh.")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    print("Aligned GT meshes:", gt_output_dir)


if __name__ == "__main__":
    main()
