"""Capture one post-pruning model and the original camera schedule for all arms."""

import random
from pathlib import Path

import torch


def final_prune_step(opt):
    if opt.adaptive_hard_pruning or opt.prune_interval <= 0:
        raise ValueError("The edge experiment requires fixed hard pruning")
    last = min(opt.iterations, opt.prune_until_iter) - 1
    step = last - last % opt.prune_interval
    if step < max(1, opt.prune_from_iter, opt.densify_until_iter) or step + 1 >= opt.iterations:
        raise ValueError("Need a fixed hard prune followed by at least one optimizer step")
    return step


def remaining_views(cameras, stack, steps):
    # Replay train.py's sampling without replacement, including the partial epoch.
    rng = random.Random()
    rng.setstate(random.getstate())
    pool = list(stack)
    names = []
    for _ in range(steps):
        if not pool:
            pool = list(cameras)
        names.append(pool.pop(rng.randint(0, len(pool) - 1)).image_name)
    return names


def save_edge_start(scene, stack, iteration, dataset, opt, pipe):
    if iteration != final_prune_step(opt):
        raise ValueError("Edge checkpoint must be captured after the last hard prune")
    cameras = scene.getTrainCameras()
    if len({c.image_name for c in cameras}) != len(cameras):
        raise ValueError("Need unique training image names to replay camera order")
    state = {
        "dataset": vars(dataset), "opt": vars(opt), "pipe": vars(pipe),
        "views": remaining_views(cameras, stack, opt.iterations - iteration),
        "test_views": [c.image_name for c in scene.getTestCameras()],
        "iteration": iteration, "model": scene.gaussians.capture(),
    }
    path = Path(scene.model_path) / "edge_start.pth"
    with path.open("xb") as f:
        torch.save(state, f)
    print(f"[ITER {iteration}] Saved post-prune state: {path}, "
          f"{len(scene.gaussians.get_xyz)} Gaussians, {len(state['views'])} views", flush=True)
