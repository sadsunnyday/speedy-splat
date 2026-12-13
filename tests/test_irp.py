import importlib.util
import json
from argparse import ArgumentParser
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from arguments import OptimizationParams
from utils.prune_score_logger import PruneScoreLogger

try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch required for IRP tests")

from utils.irp import IterativeRecoveryPruning, multiview_scores


def options(**overrides):
    parser = ArgumentParser()
    params = OptimizationParams(parser)
    opt = params.extract(parser.parse_args(["--enable_irp", "--adaptive_hard_pruning"]))
    vars(opt).update(overrides)
    return opt


def model(n):
    # Exercise the actual GaussianModel and Adam on CPU. No COLMAP, KNN or
    # PLY operations are needed to test the hard-pruning phase.
    path = Path(__file__).resolve().parents[1] / "scene" / "gaussian_model.py"
    spec = importlib.util.spec_from_file_location("gaussian_model", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict("sys.modules", {"simple_knn._C": Mock(), "plyfile": Mock()}):
        spec.loader.exec_module(module)
    g = module.GaussianModel(1)
    groups = []
    for name, attr, dims in [
            ("xyz", "_xyz", (3,)), ("f_dc", "_features_dc", (1, 3)),
            ("f_rest", "_features_rest", (3, 3)), ("opacity", "_opacity", (1,)),
            ("scaling", "_scaling", (3,)), ("rotation", "_rotation", (4,))]:
        param = torch.nn.Parameter(torch.arange(n, dtype=torch.float32).reshape(
            (n,) + (1,) * len(dims)).expand(n, *dims).clone())
        setattr(g, attr, param)
        groups.append({"params": [param], "name": name})
    g.optimizer = torch.optim.Adam(groups, lr=.01, eps=1e-15)
    g.xyz_gradient_accum = torch.zeros(n, 1)
    g.denom = torch.zeros(n, 1)
    g.max_radii2D = torch.arange(n)
    step(g)
    return g


def step(g):
    for group in g.optimizer.param_groups:
        p = group["params"][0]
        p.grad = torch.ones_like(p)
    g.mask_frozen_gradients()
    g.optimizer.step()
    g.optimizer.zero_grad(set_to_none=True)


class IRPTests(unittest.TestCase):
    def test_single_point_already_at_target(self):
        g = model(1)
        s = IterativeRecoveryPruning(options())
        s.advance(15000, g, lambda: .1, None)
        self.assertEqual(s.target, 1)
        self.assertFalse(s.should_check(15001, 1))
        self.assertIsNone(s.candidates)

    def test_recovery_triggers_early_and_uses_pre_freeze_l1(self):
        g = model(100)
        s = IterativeRecoveryPruning(options(irp_freeze_interval=250, adaptive_beta=1.0))
        def score(mode):
            return torch.arange(len(g.get_xyz), dtype=torch.float)
        s.advance(15000, g, lambda: .1, score)
        s.advance(15250, g, lambda: .2, score)
        self.assertFalse(s.should_check(15500, len(g.get_xyz)))
        self.assertTrue(s.should_check(15750, len(g.get_xyz)))
        s.advance(15750, g, lambda: .101, score)
        self.assertIsNone(s.candidates)
        s.advance(16250, g, lambda: .1, score)
        self.assertEqual(s.details["trigger_reason"], "loss_recovered")
        self.assertEqual(s.details["wait_iterations"], 1000)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA PyTorch and the installed rasterizer")
    def test_installed_cuda_scores(self):
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
        # One centered Gaussian, black background, one pixel. G=1, opacity=.25,
        # sum(rgb)=2, so the opacity derivative is 2 for either score mode.
        for argp, expected in ((False, .25), (True, 1.)):
            settings = GaussianRasterizationSettings(
                image_height=1, image_width=1, tanfovx=1., tanfovy=1.,
                bg=torch.zeros(3, device="cuda"), scale_modifier=1.,
                viewmatrix=torch.eye(4, device="cuda"), projmatrix=torch.eye(4, device="cuda"),
                sh_degree=0, campos=torch.zeros(3, device="cuda"), prefiltered=False,
                debug=False, argp_score=argp)
            opacity = torch.tensor([[.25]], device="cuda", requires_grad=True)
            probe = torch.zeros_like(opacity, requires_grad=True)
            image, _, _ = GaussianRasterizer(settings)(
                means3D=torch.tensor([[0., 0., 1.]], device="cuda"),
                means2D=torch.zeros(1, 3, device="cuda"), opacities=opacity, scores=probe,
                colors_precomp=torch.tensor([[1., .25, .75]], device="cuda"),
                scales=torch.ones(1, 3, device="cuda"),
                rotations=torch.tensor([[1., 0., 0., 0.]], device="cuda"))
            grad, result = torch.autograd.grad(image.sum(), (opacity, probe))
            self.assertAlmostEqual(grad.item(), 2., places=5)
            self.assertAlmostEqual(result.item(), expected, places=5)

    def test_freeze_recover_and_compact(self):
        g = model(10)
        s = IterativeRecoveryPruning(options(adaptive_target_fraction=.2, irp_freeze_interval=3))
        # Freeze 0..6, recover 0..2 (reversed ordering), drop 3..6.
        def score(mode):
            return torch.arange(10.) * (1 if mode == "speedy" else -1)

        def snapshot():
            for group in g.optimizer.param_groups:
                p = group["params"][0]
                state = g.optimizer.state[p]
                yield [t.detach().clone() for t in (p, state["exp_avg"], state["exp_avg_sq"])]

        before = list(snapshot())
        s.advance(15000, g, lambda: .1, score)
        for i in range(15001, 15004):
            step(g)
            self.assertEqual(s.should_check(i, 10), i == 15003)
        for old, frozen in zip(before, snapshot()):
            self.assertTrue(torch.equal(frozen[0][:7], old[0][:7]))
            self.assertFalse(torch.equal(frozen[0][7:], old[0][7:]))
        s.advance(15003, g, lambda: .2, score)
        self.assertEqual(g.max_radii2D.tolist(), [0, 1, 2, 7, 8, 9])
        self.assertEqual(len(g.denom), 6)
        self.assertEqual(len(g.xyz_gradient_accum), 6)
        for old, current in zip(before, snapshot()):
            for a, b in zip(old, current):
                self.assertTrue(torch.equal(a[:3], b[:3]))
        self.assertFalse(g._frozen_moments)
        self.assertIsNone(g._frozen_indices)
        x = g.get_xyz.detach().clone()
        step(g)
        self.assertTrue(torch.all(g.get_xyz != x))
        self.assertEqual(s.last_loss, .1)
        self.assertFalse(s.should_check(15500, 6))
        self.assertTrue(s.should_check(15503, 6))
        self.assertIsNone(s.trigger_reason(17000, .2))
        self.assertEqual(s.trigger_reason(17003, .2), "timeout")

    def test_timeout_budget_ties_and_logs(self):
        g = model(100)
        s = IterativeRecoveryPruning(options(adaptive_target_fraction=.16))
        with tempfile.TemporaryDirectory() as out:
            logger = PruneScoreLogger.create(out, {})
            for i in range(15000, 30001):
                if not s.should_check(i, len(g.get_xyz)):
                    continue
                result = s.advance(i, g, lambda: .1, lambda mode: torch.ones(len(g.get_xyz)), logger)
                if result:
                    scores, context = result
                    logger.record(scores.numpy(), context, 0.)
            def read(name):
                return [json.loads(line) for line in (Path(logger.output_dir) / name).read_text().splitlines()]
            rounds = read("rounds.jsonl")
            events = read("recovery.jsonl")
        self.assertEqual(rounds[0]["n_frozen"], 70)
        self.assertEqual(rounds[0]["n_recovered"], 28)
        self.assertEqual(rounds[0]["actual_ratio"], .42)
        self.assertAlmostEqual(rounds[0]["threshold"]["pruned_score_fraction"], .6)
        self.assertEqual(rounds[0]["issues"], [])
        self.assertEqual(rounds[1]["trigger_reason"], "timeout")
        self.assertEqual(rounds[1]["wait_iterations"], 2000)
        self.assertTrue(rounds[-1]["final_budget"])
        self.assertLessEqual(rounds[-1]["iteration"], 29500)
        self.assertEqual(len(g.get_xyz), 16)
        self.assertIsNone(s.candidates)
        self.assertEqual(events[0]["event"], "freeze")
        self.assertEqual(events[1]["event"], "prune")
        self.assertEqual(events[2]["decision"], "wait")

    def test_short_schedule_and_alternate_modes(self):
        g = model(10)
        s = IterativeRecoveryPruning(options(iterations=16000, irp_prune_score="opacity",
            irp_recovery_score="speedy", irp_recovery_ratio=.99))
        modes = []
        def score(mode):
            modes.append(mode)
            return torch.arange(10.)
        s.advance(15000, g, lambda: .2, score)
        self.assertEqual(len(s.candidates), 10)
        s.advance(15500, g, lambda: .2, score)
        self.assertEqual(modes, ["opacity", "speedy"])
        self.assertEqual(len(g.get_xyz), 1)

    def test_score_does_not_write_model_gradients(self):
        g = model(3)
        def render(view, model, pipe, bg, scores, argp_score):
            return {"render": model.get_opacity + scores * view * (2 if argp_score else 1)}
        for mode, expected in (("argp", 6), ("speedy", 3)):
            scores = multiview_scores(render, [1, 2], g, None, None, mode)
            self.assertEqual(scores.tolist(), [expected] * 3)
            self.assertIsNone(g._opacity.grad)
        opacity = multiview_scores(render, [], g, None, None, "opacity")
        self.assertTrue(torch.equal(opacity, g.get_opacity.flatten()))

    def test_invalid_options(self):
        for kw in (dict(adaptive_hard_pruning=False), dict(irp_freeze_interval=0),
                   dict(irp_recovery_ratio=1), dict(iterations=15999),
                   dict(irp_prune_score="unknown"), dict(irp_recovery_score="opacity")):
            with self.assertRaises(ValueError):
                IterativeRecoveryPruning(options(**kw))
