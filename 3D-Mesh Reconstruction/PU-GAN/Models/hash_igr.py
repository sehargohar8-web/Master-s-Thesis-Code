import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import grad


# ============================================================
# Gradient helper
# ============================================================

def gradient(inputs, outputs):
    """
    Compute df/dx for the last 3 input dimensions.

    This preserves the behavior of the original IGR code,
    where the final 3 input channels correspond to XYZ.
    """
    d_points = torch.ones_like(
        outputs,
        requires_grad=False,
        device=outputs.device
    )

    points_grad = grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=d_points,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0][..., -3:]

    return points_grad


# ============================================================
# Multi-resolution hash encoder
# ============================================================

class HashEncoder(nn.Module):
    """
    Pure PyTorch multi-resolution hash-grid encoder for 3D coordinates.

    Input:
        x: [N, 3]

    Output:
        encoded feature: [N, num_levels * level_dim]

    Coordinates are assumed to lie approximately in:
        [-bound, bound]
    """

    def __init__(
        self,
        num_levels=16,
        level_dim=2,
        base_resolution=8,
        max_resolution=256,
        log2_hashmap_size=18,
        bound=1.0,
    ):
        super().__init__()

        self.num_levels = num_levels
        self.level_dim = level_dim
        self.base_resolution = base_resolution
        self.max_resolution = max_resolution
        self.hashmap_size = 2 ** log2_hashmap_size
        self.bound = bound

        # Used for progressive Hash-IGR.
        self.active_levels = num_levels

        if num_levels > 1:
            self.per_level_scale = np.exp(
                np.log(max_resolution / base_resolution)
                / (num_levels - 1)
            )
        else:
            self.per_level_scale = 1.0

        self.resolutions = []
        self.embeddings = nn.ModuleList()

        for level in range(num_levels):
            resolution = int(
                np.floor(
                    base_resolution
                    * (self.per_level_scale ** level)
                )
            )

            resolution = max(resolution, 1)
            self.resolutions.append(resolution)

            num_vertices = (resolution + 1) ** 3
            table_size = min(
                self.hashmap_size,
                num_vertices
            )

            embedding = nn.Embedding(
                table_size,
                level_dim
            )

            nn.init.uniform_(
                embedding.weight,
                a=-1e-4,
                b=1e-4
            )

            self.embeddings.append(embedding)

        self.register_buffer(
            "corner_offsets",
            torch.tensor(
                [
                    [0, 0, 0],
                    [0, 0, 1],
                    [0, 1, 0],
                    [0, 1, 1],
                    [1, 0, 0],
                    [1, 0, 1],
                    [1, 1, 0],
                    [1, 1, 1],
                ],
                dtype=torch.long
            )
        )

    @property
    def output_dim(self):
        return self.num_levels * self.level_dim

    def hash(self, coords, table_size):
        """
        Spatial hash for integer 3D grid coordinates.

        coords:
            [..., 3]
        """
        x = coords[..., 0]
        y = coords[..., 1]
        z = coords[..., 2]

        hashed = (
            x * 1
            ^ y * 2654435761
            ^ z * 805459861
        )

        return torch.remainder(
            hashed,
            table_size
        ).long()

    def forward(self, x):
        """
        x:
            [N, 3]
        """

        # Normalize [-bound, bound] -> [0, 1]
        x = (x + self.bound) / (2.0 * self.bound)

        x = torch.clamp(
            x,
            min=0.0,
            max=1.0 - 1e-6
        )

        encoded_levels = []

        for level in range(self.num_levels):

            if level >= self.active_levels:
                encoded_levels.append(
                    torch.zeros(
                        x.shape[0],
                        self.level_dim,
                        device=x.device,
                        dtype=x.dtype
                    )
                )
                continue

            resolution = self.resolutions[level]

            pos = x * resolution
            pos_floor = torch.floor(pos).long()
            frac = pos - pos_floor.float()

            # [N, 8, 3]
            corner_coords = (
                pos_floor[:, None, :]
                + self.corner_offsets[None, :, :]
            )

            table_size = self.embeddings[level].num_embeddings

            # [N, 8]
            indices = self.hash(
                corner_coords,
                table_size
            )

            # [N, 8, level_dim]
            corner_features = self.embeddings[level](
                indices
            )

            frac_expanded = frac[:, None, :]
            offsets = self.corner_offsets[
                None, :, :
            ].float()

            weights = torch.where(
                offsets > 0,
                frac_expanded,
                1.0 - frac_expanded
            )

            weights = weights.prod(
                dim=-1,
                keepdim=True
            )

            feature = (
                corner_features * weights
            ).sum(dim=1)

            encoded_levels.append(feature)

        return torch.cat(
            encoded_levels,
            dim=-1
        )


# ============================================================
# Hash-IGR implicit network
# ============================================================

class HashImplicitNet(nn.Module):
    """
    Hash-grid implicit SDF network.

    Representation:
        XYZ -> multi-resolution hash encoding
            -> concatenate raw XYZ
            -> small Softplus MLP
            -> scalar SDF
    """

    def __init__(
        self,
        d_in=3,

        # Hash encoder
        num_levels=16,
        level_dim=2,
        base_resolution=8,
        max_resolution=256,
        log2_hashmap_size=18,
        bound=1.0,

        # Decoder
        hidden_dim=128,
        num_hidden_layers=2,

        # IGR-style initialization
        geometric_init=True,
        radius_init=1.0,
        beta=100
    ):
        super().__init__()

        if d_in < 3:
            raise ValueError(
                "d_in must be at least 3 because the last 3 dimensions are XYZ."
            )

        self.d_in = d_in
        self.latent_dim = d_in - 3

        self.encoder = HashEncoder(
            num_levels=num_levels,
            level_dim=level_dim,
            base_resolution=base_resolution,
            max_resolution=max_resolution,
            log2_hashmap_size=log2_hashmap_size,
            bound=bound,
        )

        decoder_input_dim = (
            self.d_in + self.encoder.output_dim
        )

        dims = (
            [decoder_input_dim]
            + [hidden_dim] * num_hidden_layers
            + [1]
        )

        self.num_layers = len(dims) - 1

        for layer in range(self.num_layers):

            lin = nn.Linear(
                dims[layer],
                dims[layer + 1]
            )

            if geometric_init:

                if layer == self.num_layers - 1:
                    nn.init.normal_(
                        lin.weight,
                        mean=np.sqrt(np.pi)
                        / np.sqrt(dims[layer]),
                        std=1e-5
                    )

                    nn.init.constant_(
                        lin.bias,
                        -radius_init
                    )

                else:
                    nn.init.constant_(
                        lin.bias,
                        0.0
                    )

                    nn.init.normal_(
                        lin.weight,
                        mean=0.0,
                        std=np.sqrt(2)
                        / np.sqrt(dims[layer + 1])
                    )

            setattr(
                self,
                f"lin{layer}",
                lin
            )

        if beta > 0:
            self.activation = nn.Softplus(
                beta=beta
            )
        else:
            self.activation = nn.ReLU()

    def forward(self, input):

        # Last 3 dimensions are always XYZ
        xyz = input[..., -3:]

        # Everything before XYZ is the latent code
        latent_code = input[..., :-3]

        # Hash encoding is applied only to XYZ
        hash_features = self.encoder(xyz)

        # Decoder receives latent code + XYZ + hash features
        x = torch.cat(
            [latent_code, xyz, hash_features],
            dim=-1
        )

        for layer in range(self.num_layers):

            lin = getattr(
                self,
                f"lin{layer}"
            )

            x = lin(x)

            if layer < self.num_layers - 1:
                x = self.activation(x)

        return x


# ============================================================
# Loss terms
# ============================================================

def surface_loss(sdf):
    """
    IGR surface loss:
        |f(x_surface)|
    """
    return torch.abs(sdf).mean()


def eikonal_loss(points, sdf):
    """
    Standard IGR Eikonal loss:
        (||grad f||_2 - 1)^2
    """
    g = gradient(points, sdf)

    return (
        (g.norm(dim=-1) - 1.0) ** 2
    ).mean()


def divergence_loss(points, sdf):
    """
    Divergence / Laplacian regularization:

        L_div = | div(grad f) |
              = | Delta f |

    Useful as a smoothness regularizer.

    Important:
        This requires second-order autograd and is therefore
        more expensive than standard IGR.
    """

    g = gradient(points, sdf)

    div = 0.0

    for i in range(3):

        gi = g[:, i:i + 1]

        second_grad = torch.autograd.grad(
            outputs=gi,
            inputs=points,
            grad_outputs=torch.ones_like(gi),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0][..., -3:]

        div = div + second_grad[:, i:i + 1]

    return torch.abs(div).mean()


def gradient_consistency_loss(
    model,
    points,
    sigma=0.005
):
    """
    Encourage nearby points to have similar normalized
    gradient directions.

        L_grad = 1 - cos(n(x), n(x + delta))

    This complements the Eikonal loss:

        Eikonal:
            controls gradient magnitude

        Gradient consistency:
            controls gradient direction
    """

    points_1 = points.detach().clone()

    points_2 = points_1.clone()

    # Perturb only XYZ.
    # Keep the D-FAUST latent code unchanged.
    points_2[..., -3:] = (
        points_2[..., -3:]
        + sigma * torch.randn_like(points_2[..., -3:])
    )

    points_1.requires_grad_(True)
    points_2.requires_grad_(True)

    sdf_1 = model(points_1)
    sdf_2 = model(points_2)

    g1 = gradient(
        points_1,
        sdf_1
    )

    g2 = gradient(
        points_2,
        sdf_2
    )

    n1 = F.normalize(
        g1,
        p=2,
        dim=-1,
        eps=1e-8
    )

    n2 = F.normalize(
        g2,
        p=2,
        dim=-1,
        eps=1e-8
    )

    cosine = (
        n1 * n2
    ).sum(dim=-1)

    return (
        1.0 - cosine
    ).mean()


def off_surface_loss(
    sdf,
    alpha=100.0
):
    """
    Discourage random off-surface samples from becoming
    additional zero-level sets.

        L_off = exp(-alpha * |f(x)|)

    This is useful for suppressing ghost surfaces.
    """

    return torch.exp(
        -alpha * torch.abs(sdf)
    ).mean()


def hessian_loss(points, sdf):
    """
    Optional full-Hessian regularization:

        L_H = || Hessian(f) ||_F^2

    More aggressive than divergence regularization.
    Use carefully because it may oversmooth sharp geometry.
    """

    g = gradient(points, sdf)

    loss = 0.0

    for i in range(3):

        gi = g[:, i:i + 1]

        second_grad = torch.autograd.grad(
            outputs=gi,
            inputs=points,
            grad_outputs=torch.ones_like(gi),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0][..., -3:]

        loss = loss + (
            second_grad ** 2
        ).sum(dim=-1).mean()

    return loss


# ============================================================
# Combined extended IGR loss
# ============================================================

def hash_igr_loss(
    model,
    surface_points,
    random_points,
    progress,

    lambda_surface=1.0,
    lambda_eik=0.1,

    lambda_div_init=0.05,
    lambda_grad=0.01,
    lambda_off=0.005,
    lambda_hessian=0.0,

    grad_sigma=0.005,
    off_alpha=100.0,
):
    """
    Extended Hash-IGR objective:

        L =
            lambda_surface * L_surface
            + lambda_eik * L_eikonal
            + lambda_div(t) * L_divergence
            + lambda_grad * L_gradient_consistency
            + lambda_off * L_off_surface
            + lambda_hessian * L_hessian

    where divergence regularization is annealed:

        lambda_div(t)
            = lambda_div_init * (1 - progress)

    progress:
        scalar in [0, 1]
    """

    # --------------------------------------------------------
    # Surface points
    # --------------------------------------------------------

    surface_points = (
        surface_points.detach().clone()
    )

    surface_points.requires_grad_(True)

    surface_sdf = model(
        surface_points
    )

    loss_surface = surface_loss(
        surface_sdf
    )

    # --------------------------------------------------------
    # Random / Eikonal points
    # --------------------------------------------------------

    random_points = (
        random_points.detach().clone()
    )

    random_points.requires_grad_(True)

    random_sdf = model(
        random_points
    )

    loss_eik = eikonal_loss(
        random_points,
        random_sdf
    )

    # --------------------------------------------------------
    # Divergence loss
    # --------------------------------------------------------

    if lambda_div_init > 0.0:
        loss_div = divergence_loss(
            random_points,
            random_sdf
        )
    else:
        loss_div = torch.zeros(
            (),
            device=random_points.device
        )

    lambda_div = (
        lambda_div_init
        * max(
            0.0,
            1.0 - float(progress)
        )
    )

    # --------------------------------------------------------
    # Local gradient consistency
    # --------------------------------------------------------

    if lambda_grad > 0.0:
        loss_grad = gradient_consistency_loss(
            model=model,
            points=surface_points,
            sigma=grad_sigma
        )
    else:
        loss_grad = torch.zeros(
            (),
            device=surface_points.device
        )

    # --------------------------------------------------------
    # Off-surface repulsion
    # --------------------------------------------------------

    if lambda_off > 0.0:
        loss_off = off_surface_loss(
            random_sdf,
            alpha=off_alpha
        )
    else:
        loss_off = torch.zeros(
            (),
            device=random_points.device
        )

    # --------------------------------------------------------
    # Optional Hessian loss
    # --------------------------------------------------------

    if lambda_hessian > 0.0:
        loss_hessian = hessian_loss(
            random_points,
            random_sdf
        )
    else:
        loss_hessian = torch.zeros(
            (),
            device=random_points.device
        )

    # --------------------------------------------------------
    # Total loss
    # --------------------------------------------------------

    total_loss = (
        lambda_surface * loss_surface
        + lambda_eik * loss_eik
        + lambda_div * loss_div
        + lambda_grad * loss_grad
        + lambda_off * loss_off
        + lambda_hessian * loss_hessian
    )

    loss_dict = {
        "total": total_loss.detach(),
        "surface": loss_surface.detach(),
        "eikonal": loss_eik.detach(),
        "divergence": loss_div.detach(),
        "gradient_consistency": loss_grad.detach(),
        "off_surface": loss_off.detach(),
        "hessian": loss_hessian.detach(),
        "lambda_div": lambda_div,
    }

    return total_loss, loss_dict


# ============================================================
# Progressive hash-level schedule
# ============================================================

def set_progressive_hash_levels(
    model,
    progress,
    milestones=(0.10, 0.25, 0.50),
    levels=(4, 8, 12, 16)
):
    """
    Progressive coarse-to-fine Hash-IGR schedule.

    Example:
        0%   - 10% : 4 levels
        10%  - 25% : 8 levels
        25%  - 50% : 12 levels
        50%  - 100%: 16 levels
    """

    if progress < milestones[0]:
        active = levels[0]

    elif progress < milestones[1]:
        active = levels[1]

    elif progress < milestones[2]:
        active = levels[2]

    else:
        active = levels[3]

    active = min(
        active,
        model.encoder.num_levels
    )

    model.encoder.active_levels = active

    return active


# ============================================================
# Example usage
# ============================================================

if __name__ == "__main__":

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = HashImplicitNet(
        d_in=3,

        num_levels=16,
        level_dim=2,
        base_resolution=8,
        max_resolution=256,
        log2_hashmap_size=18,
        bound=1.0,

        hidden_dim=128,
        num_hidden_layers=2,

        geometric_init=True,
        radius_init=1.0,
        beta=100,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4
    )

    # Dummy example point batches.
    surface_points = torch.randn(
        2048,
        3,
        device=device
    )

    random_points = torch.rand(
        2048,
        3,
        device=device
    ) * 2.0 - 1.0

    epoch = 0
    num_epochs = 1000

    progress = (
        epoch
        / max(
            num_epochs - 1,
            1
        )
    )

    # Optional progressive hash activation.
    active_levels = set_progressive_hash_levels(
        model,
        progress
    )

    optimizer.zero_grad()

    loss, loss_dict = hash_igr_loss(
        model=model,

        surface_points=surface_points,
        random_points=random_points,

        progress=progress,

        lambda_surface=1.0,
        lambda_eik=0.1,

        # Recommended first additional losses
        lambda_div_init=0.05,
        lambda_grad=0.01,

        # Ghost-surface suppression
        lambda_off=0.005,

        # Keep disabled initially
        lambda_hessian=0.0,

        grad_sigma=0.005,
        off_alpha=100.0,
    )

    loss.backward()
    optimizer.step()

    print(
        "active hash levels:",
        active_levels
    )

    print(
        {
            k: (
                float(v)
                if torch.is_tensor(v)
                else v
            )
            for k, v in loss_dict.items()
        }
    )
