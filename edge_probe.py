"""Replay the fine-tuning tail from a shared train.py --prepare_edge_probe state."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from utils.edge_loss import SobelEdges
from utils.edge_start import final_prune_step
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate(cameras, predict, edges, perceptual, folder):
    rows = []
    for camera in cameras:
        image = predict(camera).clamp(0, 1)
        gt = camera.original_image.cuda().clamp(0, 1)
        values = dict(l1=l1_loss(image, gt), psnr=psnr(image, gt).mean(),
                      ssim=ssim(image, gt), lpips=perceptual(image, gt).mean(),
                      **edges.metrics(image, gt))
        row = {k: v.item() for k, v in values.items()}
        if not all(map(math.isfinite, row.values())):
            raise ValueError(f"Non-finite metric for {camera.image_name}")
        rows.append(dict(view=camera.image_name, **row))
    save_table(folder / "views.csv", rows)
    return {k: sum(r[k] for r in rows) / len(rows) for k in values}


def fine_tune(model, predict, views, opt, start, edges, mode, weight):
    """Match train.py, including its skipped optimizer step on the final iteration."""
    torch.cuda.synchronize()
    begin = perf_counter()
    for step, camera in enumerate(views, start + 1):
        model.update_learning_rate(step)
        if step % 1000 == 0:
            model.oneupSHdegree()
        image = predict(camera)
        gt = camera.original_image.cuda()
        loss = (1.0 - opt.lambda_dssim) * l1_loss(image, gt) + opt.lambda_dssim * (1 - ssim(image, gt))
        if mode != "base":
            loss = loss + weight * edges.loss(image, gt, mode)
        loss.backward()
        if step < opt.iterations:
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
        if step % 500 == 0 or step == opt.iterations:
            print(f"{mode} {step}/{opt.iterations} loss={loss.item():.6f}", flush=True)
    torch.cuda.synchronize()
    return perf_counter() - begin


def main(args):
    from gaussian_renderer import render
    from lpipsPyTorch.modules.lpips import LPIPS
    from scene import GaussianModel, Scene
    from utils.general_utils import safe_state

    # Only use locally generated checkpoints. They include optimizer and scene metadata.
    state = torch.load(args.checkpoint, weights_only=False)
    opt = argparse.Namespace(**state["opt"])
    dataset = argparse.Namespace(**state["dataset"])
    pipe = argparse.Namespace(**state["pipe"])
    start = state["iteration"]
    if start != final_prune_step(opt) or len(state["views"]) != opt.iterations - start:
        raise ValueError("Invalid tail length or pruning step")
    safe_state(False, seed=opt.seed)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    dataset.model_path = str(root)
    model = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, model)
    train = {c.image_name: c for c in scene.getTrainCameras()}
    test = {c.image_name: c for c in scene.getTestCameras()}
    if not test or set(test) != set(state["test_views"]) or train.keys() & test.keys():
        raise ValueError("Missing or inconsistent held-out views")
    views = [train[name] for name in state["views"]]
    test_views = [test[name] for name in state["test_views"]]
    (root / "train_views.json").write_text(json.dumps(state["views"]), encoding="utf-8")
    metadata = {k: state[k] for k in ("dataset", "pipe", "opt", "iteration", "test_views")}
    metadata.update(weight=args.weight, checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    device=torch.cuda.get_device_name(), torch_version=torch.__version__)
    (root / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    edges = SobelEdges().cuda()
    perceptual = LPIPS("vgg").cuda().eval()
    bg = torch.full((3,), float(dataset.white_background), device="cuda")

    def predict(camera):
        return render(camera, model, pipe, bg)["render"]

    rows = []
    n = len(state["model"][1])
    for mode in ("start", "base", "sobel", "selective"):
        # Re-read the same file: optimizer.load_state_dict may retain tensor references.
        if mode != "start":
            state = torch.load(args.checkpoint, weights_only=False)
        model.restore(state["model"], opt)
        del state
        if len(model.get_xyz) != n or not model.optimizer.state:
            raise RuntimeError("Failed to restore shared Gaussian and Adam state")
        folder = root / mode
        folder.mkdir()
        dataset.model_path = scene.model_path = str(folder)
        (folder / "cfg_args").write_text(str(dataset), encoding="utf-8")
        weight = args.weight if mode in ("sobel", "selective") else 0.
        seconds = 0.
        if mode != "start":
            seconds = fine_tune(model, predict, views, opt, start, edges, mode, weight)
            if len(model.get_xyz) != n:
                raise RuntimeError("Fine-tuning changed the Gaussian count")
            scene.save(opt.iterations)
        metrics = evaluate(test_views, predict, edges, perceptual, folder)
        row = dict(mode=mode, weight=weight, gaussians=n, seconds=seconds, **metrics)
        print(json.dumps(row), flush=True)
        rows.append(row)
        save_table(root / "metrics.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trusted edge_start.pth")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--weight", type=float, default=0.5)
    args = parser.parse_args()
    if not math.isfinite(args.weight) or args.weight <= 0:
        parser.error("--weight must be finite and positive")
    main(args)
