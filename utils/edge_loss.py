"""Image-space supervision and diagnostics for the fixed-budget edge experiment."""

import torch
import torch.nn.functional as F


class SobelEdges(torch.nn.Module):
    """Signed, normalized derivatives of luminance. Ignore the outermost pixel."""

    def __init__(self):
        super().__init__()
        dx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.
        self.register_buffer("kernel", torch.stack([dx, dx.t()]).unsqueeze(1))

    def forward(self, rgb):
        if rgb.ndim != 3 or rgb.shape[0] != 3:
            raise ValueError("Expected one RGB image [3,H,W]")
        y = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        return F.conv2d(y[None, None], self.kernel)[0]

    def loss(self, image, gt, mode):
        # Sobel and luminance are linear: one convolution of the residual suffices.
        error = self(image - gt).abs()
        if mode == "sobel":
            return error.mean()
        if mode == "selective":
            # Emphasize large mismatches while keeping the mean weight at one.
            # No gradients through the weights. Limit the influence of outliers.
            weights = error.detach()
            weights = (weights / weights.mean().clamp_min(1e-8)).clamp(max=5.)
            return (weights * error).mean() / weights.mean().clamp_min(1e-8)
        raise ValueError("Unknown edge loss: " + mode)

    @torch.no_grad()
    def metrics(self, image, gt):
        """Evaluate both methods on identical edge pixels defined solely by GT."""
        ref = self(gt)
        pred = self(image)
        strength = torch.linalg.vector_norm(ref, dim=0)
        count = max(1, strength.numel() // 10)
        ids = strength.flatten().topk(count, sorted=False).indices
        pixel_error = (image - gt).abs().mean(0)[1:-1, 1:-1]
        return {
            "sobel_mae": (pred - ref).abs().mean(),
            "edge_rgb_mae": pixel_error.flatten()[ids].mean(),
        }
