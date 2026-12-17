#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import math
import time
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, validate_seed
import uuid
from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.prune_score_logger import PruneScoreLogger, collect_metadata
from utils.adaptive_pruning import AdaptivePruning
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

from compute_scene_metrics import scene_metrics

def score_func(view, gaussians, pipeline, background, scores):

    img_scores = torch.zeros_like(scores)
    img_scores.requires_grad = True

    image = render(view, gaussians, pipeline, background,
                   scores=img_scores)['render']

    # Backward computes and stores grad squared values
    # in img_scores's grad
    image.sum().backward()

    scores += img_scores.grad


def prune(scene, gaussians, pipe, background, prune_ratio, *, iteration=None, stage=None, score_logger=None, trigger_details=None):

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)
    torch.cuda.reset_peak_memory_stats()

    iter_start.record()

    with torch.enable_grad():
        pbar = tqdm(
            total=len(scene.getTrainCameras()),
            desc='Computing Pruning Scores')
        scores = torch.zeros_like(gaussians.get_opacity)
        for view in scene.getTrainCameras():
            score_func(view, gaussians, pipe, background,
                scores)
            pbar.update(1)
        pbar.close()

    logging_active = score_logger is not None and score_logger.enabled
    if logging_active:
        n_before = gaussians.get_xyz.shape[0]
    gaussians.prune_gaussians(prune_ratio, scores)

    iter_end.record()
    if logging_active:
        n_after = gaussians.get_xyz.shape[0]

    # Track peak memory usage (in bytes) and convert to MB
    peak_memory_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_memory_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
    if logging_active:
        iter_end.synchronize()
    time_ms = iter_start.elapsed_time(iter_end)
    time_min = time_ms / 60_000

    if logging_active:
        score_shape, score_dtype = list(scores.shape), str(scores.dtype)
        copy_start = time.perf_counter()
        score_array = scores.detach().cpu().numpy().reshape(-1)
        copy_ms = (time.perf_counter() - copy_start) * 1000
        context = dict(iteration=iteration, stage=stage, train_view_count=len(scene.getTrainCameras()),
                       score_shape=score_shape, score_dtype=score_dtype, n_before=n_before, n_after=n_after,
                       requested_ratio=prune_ratio, prune_cuda_time_ms=time_ms,
                       prune_peak_allocated_mib=peak_memory_allocated, prune_peak_reserved_mib=peak_memory_reserved)
        if trigger_details is not None:
            context.update(trigger_details)
        score_logger.record(score_array, context, copy_ms)

    return {
        "peak_memory_allocated" : peak_memory_allocated,
        "peak_memory_reserved" : peak_memory_reserved,
        "time_min" : time_min
    }

@torch.no_grad()
def training_view_l1(cameras, gaussians, pipe, background):
    return sum(l1_loss(render(view, gaussians, pipe, background)["render"],
                       view.original_image.cuda()).item()
               for view in cameras) / len(cameras)


def training(dataset, opt, pipe, testing_iterations, visualize_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from,
             prepare_edge_probe=False):
    edges = None
    if opt.edge_loss != "none":
        from utils.edge_loss import SobelEdges
        if prepare_edge_probe:
            raise ValueError("Prepare the shared edge probe without an extra loss")
        if opt.edge_loss not in ("sobel", "selective"):
            raise ValueError("--edge_loss must be none, sobel or selective")
        if not 1 <= opt.edge_start_iter < opt.iterations:
            raise ValueError("--edge_start_iter must precede the final iteration")
        if not math.isfinite(opt.edge_weight) or opt.edge_weight <= 0:
            raise ValueError("--edge_weight must be finite and positive")
        edges = SobelEdges().cuda()
        print(f"Edge loss: {opt.edge_loss}, weight={opt.edge_weight}, first iteration={opt.edge_start_iter}")
    if prepare_edge_probe:
        from utils.edge_start import final_prune_step
        split_step = final_prune_step(opt)
        if not dataset.eval or checkpoint:
            raise ValueError("Prepare the edge experiment from scratch with --eval")
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        checkpoint_data = torch.load(checkpoint)
        model_params, first_iter = checkpoint_data[:2]
        gaussians.restore(model_params, opt)

    adaptive = AdaptivePruning(opt) if opt.adaptive_hard_pruning else None
    if adaptive and checkpoint and first_iter >= adaptive.start:
        raise ValueError("Cannot resume adaptive hard pruning after its start iteration")

    score_logger = None
    if opt.log_prune_scores:
        metadata = collect_metadata(dataset, opt, pipe, checkpoint, first_iter,
                                    scene.getTrainCameras(), os.path.dirname(os.path.abspath(__file__)), torch)
        score_logger = PruneScoreLogger.create(scene.model_path, metadata)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    train_time_ms = 0
    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    prune_time_min = 0
    prune_peak_memory_allocated = 0
    prune_peak_memory_reserved = 0

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None
        torch.cuda.reset_peak_memory_stats()
        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True
        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        if edges is not None and iteration >= opt.edge_start_iter:
            edge = edges.loss(image, gt_image, opt.edge_loss)
            loss = loss + opt.edge_weight * edge
            if iteration == opt.edge_start_iter or iteration % 1000 == 0:
                print(f"\n[ITER {iteration}] Edge loss {opt.edge_loss}: {edge.item():.7f} "
                      f"(weight={opt.edge_weight})", flush=True)
                if tb_writer:
                    tb_writer.add_scalar("train_loss_patches/edge_loss", edge.item(), iteration)
        loss.backward()

        iter_end.record()
        # Track peak memory usage (in bytes) and convert to MB
        peak_memory_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
        peak_memory_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)


        with torch.no_grad():

            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)

                # --- Soft Pruning ---
                if (iteration >= opt.prune_from_iter) and \
                    (iteration < opt.prune_until_iter) and \
                    (iteration % opt.prune_interval == 0):

                    prune_pkg = prune(
                        scene, gaussians, pipe, background,
                        opt.densify_prune_ratio, iteration=iteration, stage="soft", score_logger=score_logger)
                    prune_time_min += prune_pkg['time_min']
                    prune_peak_memory_allocated = prune_pkg['peak_memory_allocated']
                    prune_peak_memory_reserved = prune_pkg['peak_memory_reserved']

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if iteration in checkpoint_iterations:
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

            # --- Hard Pruning ---
            if adaptive:
                if adaptive.should_check(iteration, gaussians.get_xyz.shape[0]):
                    cameras = scene.getTrainCameras()
                    current_loss = training_view_l1(cameras, gaussians, pipe, background)
                    count = gaussians.get_xyz.shape[0]
                    ratio = adaptive.decide(iteration, count, current_loss)
                    print("\n[ITER {}] adaptive L1={:.6f}, target={}, ratio={:.6f}".format(
                        iteration, current_loss, adaptive.target, ratio))
                    logging_recovery = score_logger is not None and score_logger.enabled
                    reason = adaptive.trigger_reason(iteration, current_loss) if ratio > 0 else "wait"
                    if logging_recovery and adaptive.last_iteration is not None:
                        score_logger.record_recovery(dict(
                            event="recovery_check", iteration=iteration,
                            prune_iteration=adaptive.last_iteration,
                            elapsed_iterations=iteration - adaptive.last_iteration,
                            l1=current_loss, pre_prune_l1=adaptive.last_loss,
                            l1_threshold=adaptive.beta * adaptive.last_loss,
                            decision=reason,
                        ))
                    if ratio > 0:
                        trigger_details = dict(
                            trigger_reason=reason,
                            current_l1=current_loss,
                            previous_pre_prune_l1=adaptive.last_loss,
                            l1_threshold=adaptive.beta * adaptive.last_loss if adaptive.round else None,
                            wait_iterations=iteration - adaptive.last_iteration if adaptive.round else None,
                        )
                        prune_pkg = prune(scene, gaussians, pipe, background, ratio,
                                          iteration=iteration, stage="hard_adaptive", score_logger=score_logger,
                                          trigger_details=trigger_details)
                        if score_logger is not None and score_logger.enabled:
                            post_l1 = training_view_l1(cameras, gaussians, pipe, background)
                            score_logger.record_recovery(dict(
                                event="prune", iteration=iteration, prune_iteration=iteration,
                                elapsed_iterations=0, pre_prune_l1=current_loss,
                                post_prune_l1=post_l1 if math.isfinite(post_l1) else None,
                                post_prune_l1_finite=math.isfinite(post_l1),
                                l1_threshold=adaptive.beta * current_loss, decision=reason,
                            ))
                        adaptive.record_prune(iteration, current_loss)
                        prune_time_min += prune_pkg['time_min']
                        prune_peak_memory_allocated = prune_pkg['peak_memory_allocated']
                        prune_peak_memory_reserved = prune_pkg['peak_memory_reserved']
            elif (iteration >= opt.densify_until_iter and iteration >= opt.prune_from_iter
                  and iteration < opt.prune_until_iter and iteration % opt.prune_interval == 0):
                prune_pkg = prune(scene, gaussians, pipe, background,
                                  opt.after_densify_prune_ratio, iteration=iteration,
                                  stage="hard", score_logger=score_logger)
                prune_time_min += prune_pkg['time_min']
                prune_peak_memory_allocated = prune_pkg['peak_memory_allocated']
                prune_peak_memory_reserved = prune_pkg['peak_memory_reserved']
                if prepare_edge_probe and iteration == split_step:
                    from utils.edge_start import save_edge_start
                    save_edge_start(scene, viewpoint_stack, iteration, dataset, opt, pipe)
                    if tb_writer:
                        tb_writer.close()
                    return

            # Log and save
            iter_time = iter_start.elapsed_time(iter_end)
            train_time_ms += iter_time
            train_time_min = train_time_ms / 60_000

            training_report(
                tb_writer, iteration, Ll1, loss,
                iter_time, train_time_min, prune_time_min,
                testing_iterations, visualize_iterations,
                peak_memory_allocated, peak_memory_reserved,
                prune_peak_memory_allocated, prune_peak_memory_reserved,
                scene, render,
                (pipe, background))

    if edges is not None and scene.getTestCameras():
        # Use the same held-out, unquantized image metrics as the 27k experiment.
        from pathlib import Path
        from edge_probe import evaluate, save_table
        from lpipsPyTorch.modules.lpips import LPIPS
        folder = Path(dataset.model_path)
        metrics = evaluate(scene.getTestCameras(),
                           lambda cam: render(cam, gaussians, pipe, background)["render"],
                           edges, LPIPS("vgg").cuda().eval(), folder)
        save_table(folder / "metrics.csv", [dict(mode=opt.edge_loss, weight=opt.edge_weight,
                   start=opt.edge_start_iter, gaussians=len(gaussians.get_xyz), **metrics)])


def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(
        tb_writer, iteration, Ll1, loss,
        iter_time, train_time, prune_time,
        testing_iterations, visualize_iterations,
        peak_memory_allocated, peak_memory_reserved,
        prune_peak_memory_allocated, prune_peak_memory_reserved,
        scene : Scene, renderFunc, renderArgs):

    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('time/iter_time', iter_time, iteration)
        tb_writer.add_scalar('time/train_time_minutes', train_time, iteration)
        tb_writer.add_scalar('time/prune_time_minutes', prune_time, iteration)
        tb_writer.add_scalar('counts/total_points', scene.gaussians.get_xyz.shape[0], iteration)
        tb_writer.add_scalar('memory/peak_allocated_MB', peak_memory_allocated, iteration)
        tb_writer.add_scalar('memory/peak_reserved_MB', peak_memory_reserved, iteration)
        if prune_peak_memory_allocated > 0:
            tb_writer.add_scalar('memory/prune_peak_allocated_MB', prune_peak_memory_allocated, iteration)
        if prune_peak_memory_reserved > 0:
            tb_writer.add_scalar('memory/prune_peak_reserved_MB', prune_peak_memory_reserved, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        print("\n[ITER {}] Training Time: {} minutes".format(
            iteration, train_time))

        validation_configs = (
            {'name': 'test', 'cameras' : scene.getTestCameras()},
            {'name': 'train', 'cameras' : [
                scene.getTrainCameras()[idx % len(scene.getTrainCameras())]
                for idx in range(5, 30, 5)] }
        )

        for config in validation_configs:
            name, cameras = config['name'], config['cameras']
            if cameras and len(cameras) > 0:
                metrics = scene_metrics(iteration, name, cameras,
                    scene, renderFunc, renderArgs)
                if tb_writer:
                    tb_writer.add_scalar(
                        f'metrics_{name}/L1 Loss', metrics[0], iteration)
                    tb_writer.add_scalar(
                        f'metrics_{name}/PSNR', metrics[1], iteration)
                    tb_writer.add_scalar(
                        f'metrics_{name}/SSIM', metrics[2], iteration)
                    tb_writer.add_scalar(
                        f'metrics_{name}/LPIPS', metrics[3], iteration)
                    tb_writer.add_scalar(
                        f'metrics_{name}/FPS', metrics[4], iteration)

    if (iteration in visualize_iterations) and tb_writer:
        validation_configs = (
            {'name': 'test', 'cameras' : scene.getTestCameras()},
            {'name': 'train', 'cameras' : [
                scene.getTrainCameras()[idx % len(scene.getTrainCameras())]
                for idx in range(5, 30, 5)] }
        )
        for config in validation_configs:
            for viewpoint in config['cameras'][:5]:
                image = torch.clamp(
                    renderFunc(
                        viewpoint, scene.gaussians, *renderArgs
                    )["render"],
                    0.0, 1.0)
                gt_image = torch.clamp(
                    viewpoint.original_image.to("cuda"),
                    0.0, 1.0)

                tb_writer.add_images(
                    config['name'] + "_view_{}/render".format(
                        viewpoint.image_name),
                    image[None], global_step=iteration)
                tb_writer.add_images(
                    config['name'] + "_view_{}/ground_truth".format(
                        viewpoint.image_name),
                    gt_image[None], global_step=iteration)

        torch.cuda.empty_cache()


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 15_000, 30_000])
    parser.add_argument("--visualize_iterations", nargs="+", type=int, default=[7_000, 15_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--prepare_edge_probe", action="store_true",
                        help="Stop immediately after final fixed hard pruning and save a shared fine-tuning state")
    args = parser.parse_args(sys.argv[1:])
    try:
        validate_seed(args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet, seed=args.seed)
    print("Training seed: {}".format(args.seed))

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.visualize_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from,
             prepare_edge_probe=args.prepare_edge_probe)

    # All done
    print("\nTraining complete.")
