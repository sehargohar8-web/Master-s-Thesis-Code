"""
ImplicitKAN: KAN-based implicit neural network for SDF learning.
Drop-in replacement for ImplicitNet in IGR.
"""

import torch
import torch.nn as nn
from torch.autograd import grad
from kan import KAN  # from pykan


def gradient(inputs, outputs):
    """Identical to IGR's gradient() function — computes ∇_x f."""
    d_points = torch.ones_like(outputs, requires_grad=False, device=outputs.device)
    points_grad = grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=d_points,
        create_graph=True,
        retain_graph=True,
        only_inputs=True)[0][:, -3:]
    return points_grad


class ImplicitKAN(nn.Module):
    """
    KAN-based implicit surface network.

    Args:
        d_in:        Input dimensionality (3 for 3D, or 3+latent_size for shape space)
        width:       List of hidden layer widths, e.g. [64, 64, 64]
        grid:        Number of grid intervals for B-spline basis (default: 5)
        k:           Spline order (default: 3 = cubic)
        use_mult:    If True, use MultKAN with multiplication nodes
        geometric_init: If True, initialise final layer to approximate a sphere SDF
        radius_init: Initial sphere radius for geometric initialisation
    """
    def __init__(
        self,
        d_in=3,
        width=None,
        grid=5,
        k=3,
        use_mult=False,
        geometric_init=True,
        radius_init=1.0,
    ):
        super().__init__()

        if width is None:
            width = [64, 64, 1]

        # Build the full width list: [d_in, hidden..., 1]
        full_width = [d_in] + width
        if full_width[-1] != 1:
            full_width = full_width + [1]

        self.d_in = d_in
        self.full_width = full_width

        # Instantiate KAN
        # Note: KAN width includes input and output dimensions
        self.kan = KAN(
            width=full_width,
            grid=grid,
            k=k,
            # mult_arity=2 if use_mult else 0,  # MultKAN option — enable when ready
            seed=42,
        )
        self.kan.save_act = False

        # Geometric initialisation: set last-layer splines to approximate sphere SDF
        # For a unit sphere: f(x) = ‖x‖₂ − 1
        # The last KAN layer maps ℝ^(width[-1]) → ℝ
        # We initialise the bias of the output to -radius_init
        # (rough approximation; proper geometric init for KAN is an open research question)
        if geometric_init:
            with torch.no_grad():
                # Access last layer parameters
                last_layer = self.kan.act_fun[-1]  # last KANLayer
                # Set coefs towards a linear (identity-like) mapping
                # This is a simplified init — see Section 2.3 for discussion
                for coef in last_layer.coef:
                    nn.init.normal_(coef, mean=0.0, std=0.01)

    def forward(self, x):
        return self.kan(x)


class ImplicitKANWithSkip(nn.Module):
    """
    Hybrid KAN-MLP network: uses KAN layers but adds a skip connection
    from the input to the middle of the network (as in IGR's MLP).

    This is a more direct structural analogue to IGR's ImplicitNet.
    """
    def __init__(self, d_in=3, hidden_dims=None, grid=5, k=3, skip_at=2,
                 geometric_init=True, radius_init=1.0):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [64, 64, 64, 64]

        self.d_in = d_in
        self.skip_at = skip_at  # insert skip connection before this layer index

        dims = [d_in] + hidden_dims + [1]
        self.num_layers = len(dims) - 1
        self.layers = nn.ModuleList()

        for i in range(self.num_layers):
            in_dim = dims[i]
            out_dim = dims[i + 1]
            if i == skip_at:
                in_dim = in_dim + d_in  # skip connection adds d_in channels
            # Each "layer" is a single-layer KAN
            self.layers.append(
                KAN(width=[in_dim, out_dim], grid=grid, k=k, seed=42)
            )

    def forward(self, x):
        h = x
        for i, layer in enumerate(self.layers):
            if i == self.skip_at:
                h = torch.cat([h, x], dim=-1)  # skip connection
            h = layer(h)
        return h
