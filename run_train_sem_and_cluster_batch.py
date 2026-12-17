#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


REQUIRED_DATA_DIRS = ("images", "masks", "mask_instances", "sparse")
CLUSTER_ALG = "dbscan"
CLUSTER_DEVICE = "cpu"


@dataclass(frozen=True)
class DatasetJob:
    dataset_dir: Path
    model_dir: Path
    train_ply_path: Path
    cluster_ply_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run train_sem.py and instance_embedding_clustering.py sequentially over "
            "all immediate dataset folders under an input root."
        )
    )
    parser.add_argument(
        "--input_root",
        type=Path,
        default=Path("/home/samuelemara/Fruit3DGS/samuele/input"),
        help="Root folder containing the dataset folders",
    )
    parser.add_argument(
        "--dataset_glob",
        default="*",
        help="Glob used to discover dataset folders under --input_root",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=Path("/home/samuelemara/Fruit3DGS/samuele/output"),
        help="Root folder where per-dataset train_sem outputs will be written",
    )
    parser.add_argument(
        "--train_iterations",
        type=int,
        default=30000,
        help="Iteration count for train_sem.py and the matching ply iteration for clustering",
    )
    parser.add_argument(
        "--cluster_iterations",
        type=int,
        default=1000,
        help="Optimization iterations for instance_embedding_clustering.py",
    )
    parser.add_argument(
        "--topk_contrib",
        type=int,
        default=2,
        help="topk_contrib passed to train_sem.py",
    )
    parser.add_argument(
        "--percent_dense",
        type=float,
        default=0.001,
        help="percent_dense passed to train_sem.py",
    )
    parser.add_argument(
        "--sem_threshold",
        type=float,
        default=0.3,
        help="sem_threshold passed to train_sem.py",
    )
    parser.add_argument(
        "--cluster_fg_thresh",
        type=float,
        default=0.7,
        help="Foreground semantic threshold passed to instance_embedding_clustering.py",
    )
    parser.add_argument(
        "--cluster_contribs",
        type=int,
        default=1,
        help="Contributor count passed to instance_embedding_clustering.py",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing per-dataset model outputs before rerunning",
    )
    parser.add_argument(
        "--cluster_only",
        action="store_true",
        help="Reuse existing train_sem outputs and rerun only instance_embedding_clustering.py",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the commands without executing them",
    )
    return parser.parse_args()


def list_dataset_dirs(input_root: Path, pattern: str) -> list[Path]:
    return sorted(path for path in input_root.glob(pattern) if path.is_dir())


def validate_dataset_dir(dataset_dir: Path) -> None:
    missing = [name for name in REQUIRED_DATA_DIRS if not (dataset_dir / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"{dataset_dir} is missing required folders: {', '.join(missing)}")

    sparse0 = dataset_dir / "sparse" / "0"
    if not sparse0.is_dir():
        raise FileNotFoundError(f"{dataset_dir} is missing sparse/0")


def build_job(dataset_dir: Path, output_root: Path, train_iterations: int) -> DatasetJob:
    model_dir = output_root / dataset_dir.name / "train_sem"
    train_ply_path = model_dir / f"point_cloud/iteration_{train_iterations}/point_cloud.ply"
    cluster_ply_path = model_dir / f"point_cloud/iteration_{train_iterations}/filtered_scene_clusters_cc.ply"
    return DatasetJob(
        dataset_dir=dataset_dir,
        model_dir=model_dir,
        train_ply_path=train_ply_path,
        cluster_ply_path=cluster_ply_path,
    )


def is_non_empty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def has_directory_contents(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def train_output_ready(job: DatasetJob) -> bool:
    return has_directory_contents(job.model_dir) and is_non_empty_file(job.train_ply_path)


def cluster_output_ready(job: DatasetJob) -> bool:
    iteration_dir = job.train_ply_path.parent
    candidates = (
        job.cluster_ply_path,
        iteration_dir / "scene_clusters.ply",
        iteration_dir / "filtered_scene_clusters.ply",
    )
    return any(is_non_empty_file(path) for path in candidates)


def cluster_output_files(job: DatasetJob) -> list[Path]:
    iteration_dir = job.train_ply_path.parent
    return [
        iteration_dir / "scene_clusters.ply",
        iteration_dir / "filtered_scene_clusters.ply",
        iteration_dir / "filtered_scene_clusters_cc.ply",
        iteration_dir / "filtered_scene_clusters_cc_no_bkg.ply",
        iteration_dir / "filtered_scene_clusters_cc_no_bkg_obbs.json",
        iteration_dir / "estimated_clusters.ply",
        iteration_dir / "semantic_cleaned_down_sampled.ply",
        iteration_dir / "semantic_cleaned_down_sampled_cluster.ply",
    ]


def clear_cluster_outputs(job: DatasetJob, dry_run: bool) -> None:
    for path in cluster_output_files(job):
        if path.exists():
            print(f"[INFO] Removing previous clustering artifact: {path}")
            if not dry_run:
                path.unlink()


def run_command(cmd: list[str], dry_run: bool) -> None:
    print(" ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    repo_root = Path("/home/samuelemara/Fruit3DGS").resolve()
    train_script = repo_root / "train_sem.py"
    cluster_script = repo_root / "instance_embedding_clustering.py"

    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    if not input_root.is_dir():
        raise SystemExit(f"Invalid input root: {input_root}")
    if not train_script.is_file():
        raise SystemExit(f"Missing train_sem.py: {train_script}")
    if not cluster_script.is_file():
        raise SystemExit(f"Missing instance_embedding_clustering.py: {cluster_script}")

    dataset_dirs = list_dataset_dirs(input_root, args.dataset_glob)
    if not dataset_dirs:
        raise SystemExit(f"No dataset folders found in {input_root} with glob {args.dataset_glob!r}")

    jobs: list[DatasetJob] = []
    for dataset_dir in dataset_dirs:
        validate_dataset_dir(dataset_dir)
        jobs.append(build_job(dataset_dir, output_root, args.train_iterations))

    print(f"[INFO] Python: {sys.executable}")
    print(f"[INFO] Found {len(jobs)} datasets under {input_root}")
    print(f"[INFO] Output root: {output_root}")

    failures: list[tuple[str, str]] = []
    for job in jobs:
        print(f"\n[INFO] Dataset: {job.dataset_dir.name}")
        print(f"[INFO] Model dir: {job.model_dir}")

        if job.model_dir.exists():
            if args.overwrite and not args.cluster_only:
                print(f"[INFO] Removing existing model dir: {job.model_dir}")
                if not args.dry_run:
                    shutil.rmtree(job.model_dir)

        train_ready = train_output_ready(job)
        cluster_ready = cluster_output_ready(job)

        if args.cluster_only:
            if not train_ready:
                failures.append(
                    (
                        job.dataset_dir.name,
                        f"--cluster_only requires an existing trained semantic model: {job.train_ply_path}",
                    )
                )
                print(
                    "[WARN] Failed "
                    f"{job.dataset_dir.name}: --cluster_only requires {job.train_ply_path}"
                )
                continue
            clear_cluster_outputs(job, dry_run=args.dry_run)
            cluster_ready = False
        elif args.overwrite:
            train_ready = False
            cluster_ready = False

        if not args.cluster_only and not args.overwrite and job.model_dir.exists() and not train_ready:
            print(f"[INFO] Incomplete train_sem output detected, rebuilding: {job.model_dir}")
            if not args.dry_run:
                shutil.rmtree(job.model_dir)
            train_ready = False
            cluster_ready = False

        if train_ready and cluster_ready:
            print(f"[INFO] All expected outputs already exist, skipping dataset: {job.model_dir}")
            continue

        if not args.dry_run:
            job.model_dir.parent.mkdir(parents=True, exist_ok=True)

        mask_dir = job.dataset_dir / "masks"
        mask_inst_dir = job.dataset_dir / "mask_instances"

        train_cmd = [
            sys.executable,
            str(train_script),
            "-s",
            str(job.dataset_dir),
            "-m",
            str(job.model_dir),
            "--mask_dir",
            str(mask_dir),
            "--topk_contrib",
            str(args.topk_contrib),
            "--percent_dense",
            str(args.percent_dense),
            "--sem_threshold",
            str(args.sem_threshold),
            "--iterations",
            str(args.train_iterations),
            "--test_iterations",
            str(args.train_iterations),
            "--save_iterations",
            str(args.train_iterations),
            "--disable_viewer",
        ]

        cluster_cmd = [
            sys.executable,
            str(cluster_script),
            "--colmap_dir",
            str(job.dataset_dir),
            "--model_dir",
            str(job.model_dir),
            "--mask_dir",
            str(mask_dir),
            "--mask_inst_dir",
            str(mask_inst_dir),
            "--ply_iteration",
            str(args.train_iterations),
            "--contribs",
            str(args.cluster_contribs),
            "--iterations",
            str(args.cluster_iterations),
            "--fg_thresh",
            str(args.cluster_fg_thresh),
            "--cluster_alg",
            CLUSTER_ALG,
            "--device",
            CLUSTER_DEVICE,
        ]

        try:
            if args.cluster_only:
                print(f"[INFO] train_sem.py skipped (--cluster_only): {job.train_ply_path}")
            elif train_ready:
                print(f"[INFO] train_sem.py already complete: {job.train_ply_path}")
            else:
                print("[INFO] train_sem.py")
                run_command(train_cmd, dry_run=args.dry_run)
                if not args.dry_run and not train_output_ready(job):
                    raise RuntimeError(
                        f"train_sem.py did not produce expected file: {job.train_ply_path}"
                    )

            if cluster_ready:
                print(f"[INFO] instance_embedding_clustering.py already complete: {job.cluster_ply_path}")
            else:
                print("[INFO] instance_embedding_clustering.py")
                run_command(cluster_cmd, dry_run=args.dry_run)
                if not args.dry_run and not cluster_output_ready(job):
                    raise RuntimeError(
                        "instance_embedding_clustering.py did not produce expected file: "
                        f"{job.cluster_ply_path}"
                    )
        except Exception as exc:
            failures.append((job.dataset_dir.name, str(exc)))
            print(f"[WARN] Failed {job.dataset_dir.name}: {exc}")

    print(f"\n[INFO] Done. Failures: {len(failures)}")
    if failures:
        for name, error in failures:
            print(f"[WARN] {name}: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
