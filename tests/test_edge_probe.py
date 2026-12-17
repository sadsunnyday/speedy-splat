import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from edge_probe import fine_tune
from utils.edge_loss import SobelEdges
from utils.edge_start import final_prune_step, remaining_views
from utils.loss_utils import l1_loss, ssim


class EdgeProbeTest(unittest.TestCase):
    def test_schedule_stops_after_fixed_pruning(self):
        opt = SimpleNamespace(adaptive_hard_pruning=False, prune_interval=3000,
                              iterations=30000, prune_until_iter=30000,
                              prune_from_iter=6000, densify_until_iter=15000)
        self.assertEqual(final_prune_step(opt), 27000)
        opt.adaptive_hard_pruning = True
        with self.assertRaises(ValueError):
            final_prune_step(opt)

    def test_replay_keeps_partial_epoch_and_rng(self):
        cameras = [SimpleNamespace(image_name=str(i)) for i in range(9)]
        stack = cameras[3:]
        state = random.getstate()
        order = remaining_views(cameras, stack, 30)
        self.assertEqual(random.getstate(), state)
        rng = random.Random()
        rng.setstate(state)
        pool = stack.copy()
        for name in order:
            if not pool:
                pool = cameras.copy()
            self.assertEqual(name, pool.pop(rng.randint(0, len(pool) - 1)).image_name)
        self.assertEqual(len(stack), 6)
        self.assertEqual(len(order), 30)

    def test_edges_and_gradients(self):
        edges = SobelEdges()
        gt = torch.zeros(3, 20, 20)
        gt[:, :, 10:] = 1
        self.assertAlmostEqual(edges(gt)[0].max().item(), 0.5)
        self.assertTrue(torch.allclose(edges(gt)[1], torch.zeros(18, 18)))
        self.assertEqual(edges.metrics(gt, gt)["edge_rgb_mae"], 0.)
        for mode in ("sobel", "selective"):
            image = gt.clone().requires_grad_()
            value = edges.loss(image, gt, mode)
            value.backward()
            self.assertEqual(value.item(), 0)
            self.assertEqual(image.grad.abs().sum().item(), 0)
            image = (gt * 0.7 + 0.15).requires_grad_()
            value = edges.loss(image, gt, mode)
            value.backward()
            self.assertTrue(torch.isfinite(image.grad).all())
            self.assertGreater(image.grad.abs().sum().item(), 0.)
            # Restoring contrast should be a descent direction. A pixel-wise
            # step can create new transitions on either side of the edge.
            self.assertLess((image.grad * (gt - image)).sum().item(), 0.)
            self.assertLess(edges.loss((image + gt) / 2, gt, mode), value)

    @patch("torch.cuda.synchronize")
    def test_control_matches_original_update(self, _sync):
        gt = torch.rand(3, 14, 14)
        view = SimpleNamespace(original_image=SimpleNamespace(cuda=lambda: gt))
        initial = torch.rand_like(gt)
        ref = initial.clone().requires_grad_()
        opt = SimpleNamespace(iterations=3, lambda_dssim=0.2)
        ref_opt = torch.optim.Adam([ref], lr=0.01)
        (0.8 * l1_loss(ref, gt) + 0.2 * (1 - ssim(ref, gt))).backward()
        ref_opt.step()
        for mode in ("base", "sobel", "selective"):
            p = initial.clone().requires_grad_()
            model = SimpleNamespace(optimizer=torch.optim.Adam([p], lr=0.01),
                                    update_learning_rate=lambda step: None)
            fine_tune(model, lambda _: p, [view, view], opt, 1, SobelEdges(), mode, 0.5)
            self.assertEqual(model.optimizer.state[p]["step"].item(), 1)
            self.assertTrue(torch.isfinite(p).all())
            if mode == "base":
                self.assertTrue(torch.equal(p, ref))
            else:
                self.assertFalse(torch.equal(model.optimizer.state[p]["exp_avg"],
                                             ref_opt.state[ref]["exp_avg"]))
