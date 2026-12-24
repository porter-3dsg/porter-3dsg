#!/usr/bin/env python3
"""Apply the archived ReasoningGraph capture/build changes to pinned ROS sources."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parent
DEEPSEEK = "semantic_inference/semantic_inference_python/src/semantic_inference_python/models/deepseek"


def git(repo, *args, check=True, capture_output=False):
    return subprocess.run(["git", "-C", str(repo), *args], check=check,
                          capture_output=capture_output, text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--clip-checkpoint", required=True, type=Path)
    args = parser.parse_args()
    src = args.workspace.resolve() / "src"
    checkpoint = args.clip_checkpoint.resolve(strict=True)
    repos = yaml.safe_load((ROOT / "workspace.repos").read_text())["repositories"]
    # The pinned semantic_inference repository imports this fork but does not
    # track the checkout as a gitlink. Verify the nested clone as well.
    repos[DEEPSEEK] = {"version": "3600e177128bd13fe9c6fa2ddea56a3d9945765b"}
    if not (src / DEEPSEEK / "deepseek_vl2/models").is_dir():
        parser.error("Missing DeepSeek-VL2 source checkout; see capture/README.md")

    for name, spec in repos.items():
        repo = src / name
        actual = git(repo, "rev-parse", "HEAD", capture_output=True).stdout.strip()
        if actual != spec["version"]:
            raise RuntimeError(f"{name}: expected {spec['version']}, got {actual}")

    pending = []
    for patch in sorted((ROOT / "patches").glob("*.patch")):
        repo = src / patch.stem
        if git(repo, "apply", "--reverse", "--check", str(patch),
               check=False, capture_output=True).returncode == 0:
            print(f"[workspace] {patch.stem}: patch already applied")
            continue
        git(repo, "apply", "--check", str(patch))
        pending.append((repo, patch))
    for repo, patch in pending:
        git(repo, "apply", str(patch))
        print(f"[workspace] patched {repo.name}")

    config = ROOT / "config"
    semantic = src / "semantic_inference/semantic_inference/config"
    shutil.copy2(config / "ade20k_tier13_label_space.yaml", src / "reasoning_hydra/config/label_spaces")
    shutil.copy2(config / "ade20k_tier13_colors.csv", semantic)
    shutil.copy2(config / "ade20k_tier13.yaml", semantic / "label_groupings")

    cfg = yaml.safe_load((config / "openset_segmentation_h14.yaml").read_text())
    cfg["clip_model"]["pretrained"] = str(checkpoint)
    path = (src / "semantic_inference/semantic_inference_ros/config" /
            "openset_segmentation.yaml")
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env_link = src / "semantic_inference/semantic_inference_python/ros_semantics_env"
    python_env = Path(sys.prefix).resolve()
    if env_link.is_symlink() or env_link.exists():
        if env_link.resolve() != python_env:
            raise RuntimeError(f"{env_link} points to a different Python environment; "
                               "use the intended ROS environment before configuring")
    else:
        env_link.symlink_to(python_env, target_is_directory=True)
    print("[workspace] ViT-H-14, 1280-pixel YOLOE, vocabulary and capture config ready")


if __name__ == "__main__":
    main()
