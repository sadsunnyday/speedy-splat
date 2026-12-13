"""Iterative recovery pruning for the adaptive hard-pruning phase."""
import math

import torch

from utils.adaptive_pruning import AdaptivePruning


def multiview_scores(render, cameras, gaussians, pipe, background, mode):
    if mode == "opacity":
        return gaussians.get_opacity.detach().flatten()
    scores = torch.zeros_like(gaussians.get_opacity)
    # Request only the rasterizer's per-Gaussian score output. Accumulating
    # image.sum().backward() on the model here would pollute the next Adam step.
    with torch.enable_grad():
        for view in cameras:
            probe = torch.zeros_like(scores, requires_grad=True)
            image = render(view, gaussians, pipe, background, scores=probe,
                           argp_score=mode == "argp")["render"]
            scores.add_(torch.autograd.grad(image.sum(), probe)[0])
    return scores.flatten()


def lowest_indices(scores, count):
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite IRP scores")
    # Exactly count rows even for tied scores. Preserve input order on ties.
    return torch.argsort(scores, stable=True)[:count].clone()


class IterativeRecoveryPruning(AdaptivePruning):
    def __init__(self, opt):
        super().__init__(opt)
        self.duration = opt.irp_freeze_interval
        self.recover = opt.irp_recovery_ratio
        self.prune_score = opt.irp_prune_score
        self.recovery_score = opt.irp_recovery_score
        if not opt.adaptive_hard_pruning:
            raise ValueError("--enable_irp requires --adaptive_hard_pruning")
        if self.prune_score not in ("speedy", "opacity") or self.recovery_score not in ("argp", "speedy"):
            raise ValueError("IRP requires --irp_prune_score speedy|opacity and --irp_recovery_score argp|speedy")
        if self.duration <= 0 or not 0 <= self.recover < 1:
            raise ValueError("IRP requires a positive freeze interval and 0 <= recovery ratio < 1")
        # Reserve a full check interval for fine-tuning before the final save.
        self.latest_start = self.stop - self.interval - self.duration
        if self.start < 1 or self.start > self.latest_start:
            raise ValueError("Insufficient training time for IRP freeze and final fine-tuning")
        self.timeout_steps = math.ceil(self.max_wait / self.interval) * self.interval
        self.candidates = None
        self.details = None

    def should_check(self, iteration, count):
        if self.candidates is not None:
            return iteration == self.details["freeze_iteration"] + self.duration
        if self.target is None:
            return iteration == self.start
        if count <= self.target:
            return False
        # Checks are relative to actual deletion, even for non-aligned durations.
        elapsed = iteration - self.last_iteration
        return iteration <= self.latest_start and elapsed > 0 and elapsed % self.interval == 0

    @torch.no_grad()
    def advance(self, iteration, gaussians, measure_l1, score, logger=None):
        """Run at a scheduled check after optimizer.step(). Return scores for logging."""
        if self.candidates is not None:
            return self._resolve(iteration, gaussians, measure_l1, score, logger)

        count = gaussians.get_xyz.shape[0]
        loss = measure_l1()
        remove = self.deletion_count(iteration, count, loss)
        reason = self.trigger_reason(iteration, loss) if remove else "wait"
        elapsed = iteration - self.last_iteration if self.round else None
        threshold = self.beta * self.last_loss if self.round else None
        if logger and self.round:
            logger.record_recovery(dict(
                event="recovery_check", iteration=iteration, prune_iteration=self.last_iteration,
                elapsed_iterations=elapsed, pre_prune_l1=self.last_loss, l1=loss,
                l1_threshold=threshold, decision=reason))
        if not remove:
            return

        # If even a single timeout could leave the next round unfinished, close
        # the budget now. Never start an extra round solely to hit a deadline.
        final = iteration + self.duration + self.timeout_steps > self.latest_start
        if final:
            remove = count - self.target
        frozen = min(count, round(remove / (1 - self.recover)))
        candidates = lowest_indices(score(self.prune_score), frozen)
        gaussians.freeze_points(candidates)
        self.candidates = candidates
        self.details = dict(freeze_iteration=iteration, trigger_reason=reason,
                            previous_pre_prune_l1=self.last_loss, wait_iterations=elapsed,
                            current_l1=loss, l1_threshold=threshold, target_count=self.target,
                            n_frozen=frozen, planned_delete=remove, final_budget=final,
                            prune_score=self.prune_score, recovery_score=self.recovery_score)
        if logger:
            logger.record_recovery(dict(self.details, event="freeze", iteration=iteration,
                                        n_before=count, decision=reason))
        print("\n[ITER {}] IRP {}: froze {}, planned deletion {}, target {}".format(
            iteration, reason, frozen, remove, self.target))

    def _resolve(self, iteration, gaussians, measure_l1, score, logger):
        details = self.details
        count = gaussians.get_xyz.shape[0]
        remove = details["planned_delete"]
        before = measure_l1() if logger else None
        scores = score(self.recovery_score).index_select(0, self.candidates)
        indices = self.candidates.index_select(0, lowest_indices(scores, remove))
        delete = torch.zeros(count, device=indices.device, dtype=torch.bool)
        delete[indices] = True
        gaussians.finish_freeze(delete)
        self.candidates = self.details = None
        self.record_prune(iteration, details["current_l1"])
        after_count = gaussians.get_xyz.shape[0]
        if after_count != count - remove:
            raise RuntimeError("IRP deletion count mismatch")
        restored = details["n_frozen"] - remove
        print("\n[ITER {}] IRP restored {}, deleted {}, remaining {}".format(
            iteration, restored, remove, after_count))
        if logger:
            post = measure_l1()
            logger.record_recovery(dict(
                event="prune", iteration=iteration, prune_iteration=iteration,
                freeze_iteration=details["freeze_iteration"], elapsed_iterations=0,
                pre_prune_l1=self.last_loss, pre_delete_l1=before if math.isfinite(before) else None,
                post_prune_l1=post if math.isfinite(post) else None, post_prune_l1_finite=math.isfinite(post),
                l1_threshold=self.beta * self.last_loss, decision=details["trigger_reason"],
                n_frozen=details["n_frozen"], n_recovered=restored, n_pruned=remove,
                n_before=count, n_after=after_count))
        return scores, dict(details, stage="hard_irp", iteration=iteration,
                            n_before=count, n_after=after_count, n_recovered=restored,
                            requested_ratio=remove / count, score_scope="frozen_candidates")
