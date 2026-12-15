"""MGNet for T1-guided FLAIR reconstruction."""
import torch
from torch import nn
from torch.nn import functional as F

from .mri import A, DataConsistency, canonical_mask, initialize


class FlairInitialization(nn.Module):

    def forward(self, x0, mask, reference):
        if x0.ndim != 4 or x0.shape[1] != 1 or reference.shape != x0.shape:
            raise ValueError("need matching [B, 1, H, W] shapes")
        if not x0.is_floating_point() or reference.dtype != x0.dtype or reference.device != x0.device:
            raise ValueError("FLAIR and T1 must use the same real precision and device")
        return x0, canonical_mask(mask, x0)


def shallow_encoder(width):
    return nn.Sequential(
        nn.Conv2d(1, width, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(width, width, 3, padding=1),
    )


class _AttentionParameters(nn.Module):

    def __init__(self, width=8, window=5):
        super().__init__()
        if width < 1 or window < 1 or window % 2 == 0:
            raise ValueError("width must be positive and window must be positive and odd")
        self.window = window
        self.flair_encoder = shallow_encoder(width)
        self.t1_encoder = shallow_encoder(width)
        self.value = nn.Conv2d(width, width, 1, bias=False)
        self.null_logit = nn.Parameter(torch.zeros(()))

    def neighborhoods(self, features):
        batch, channels, height, width = features.shape
        patches = F.unfold(features, self.window, padding=self.window // 2)
        return patches.reshape(batch, channels, self.window ** 2, height, width)


class GuidedGraphUpdate(nn.Module):

    @staticmethod
    def edge_weights(target, matched, support):
        target = F.normalize(target, dim=1, eps=1e-4)
        matched = F.normalize(matched, dim=1, eps=1e-4)

        def affinity(f1, f2, r1, r2, c1, c2):
            target_dist = (f1 - f2).square().sum(1, keepdim=True)
            ref_dist = (r1 - r2).square().sum(1, keepdim=True)
            return torch.exp(-target_dist - c1 * c2 * ref_dist)

        horizontal = affinity(target[..., :-1], target[..., 1:],
                              matched[..., :-1], matched[..., 1:],
                              support[..., :-1], support[..., 1:])
        vertical = affinity(target[:, :, :-1], target[:, :, 1:],
                            matched[:, :, :-1], matched[:, :, 1:],
                            support[:, :, :-1], support[:, :, 1:])
        return horizontal, vertical

    def forward(self, x, target, matched, support):
        horizontal, vertical = self.edge_weights(target, matched, support)
        dx = horizontal * (x[..., :-1] - x[..., 1:])
        dy = vertical * (x[:, :, :-1] - x[:, :, 1:])
        return (F.pad(dx, (0, 1)) - F.pad(dx, (1, 0))
                + F.pad(dy, (0, 0, 0, 1)) - F.pad(dy, (0, 0, 1, 0)))


class NAFBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()
        expanded = 2 * channels
        self.spatial_norm = nn.LayerNorm(channels, eps=1e-6)
        self.expand = nn.Conv2d(channels, expanded, 1)
        self.depthwise = nn.Conv2d(expanded, expanded, 3, padding=1, groups=expanded)
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))
        self.spatial_out = nn.Conv2d(channels, channels, 1)
        self.channel_norm = nn.LayerNorm(channels, eps=1e-6)
        self.channel_expand = nn.Conv2d(channels, expanded, 1)
        self.channel_out = nn.Conv2d(channels, channels, 1)
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def normalize(x, norm):
        return norm(x.movedim(1, -1)).movedim(-1, 1)

    @staticmethod
    def gate(x):
        left, right = x.chunk(2, dim=1)
        return left * right

    def forward(self, x):
        features = self.normalize(x, self.spatial_norm)
        features = self.gate(self.depthwise(self.expand(features)))
        x = x + self.beta * self.spatial_out(features * self.attention(features))
        features = self.channel_expand(self.normalize(x, self.channel_norm))
        return x + self.gamma * self.channel_out(self.gate(features))


class _RefinementParameters(nn.Module):

    def __init__(self, match_width, channels, detail_gate):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(2, channels, 3, padding=1), NAFBlock(channels))
        self.coarse = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 2, stride=2),
            NAFBlock(2 * channels), NAFBlock(2 * channels),
            nn.Conv2d(2 * channels, 4 * channels, 1), nn.PixelShuffle(2),
        )
        self.decoder = NAFBlock(channels)
        self.flair_out = nn.Conv2d(channels, 1, 1)
        self.t1_gate = nn.Sequential(nn.Conv2d(2 * match_width + 1, channels, 1), nn.Sigmoid())
        self.guided_out = nn.Conv2d(channels, 1, 1, bias=False)
        self.detail_gate = detail_gate


class _InitialStage(nn.Module):

    def __init__(self, width, window, graph_step=0.125, detail_width=32, detail_gate=True):
        super().__init__()
        if not 0 <= graph_step <= 0.25:
            raise ValueError("graph_step must lie in [0, 0.25] for four-neighbour diffusion")
        self.graph = GuidedGraphUpdate()
        self.graph_step = graph_step
        self.match = _AttentionParameters(width, window)
        self.detail = _RefinementParameters(width, detail_width, detail_gate)
        self.dc = DataConsistency()


class LocalCrossModalAttention(_AttentionParameters):

    def __init__(self, width=8, window=5, match_correction=0.1):
        super().__init__(width, window)
        if not 0 <= match_correction <= 1:
            raise ValueError('match_correction must be in [0,1]')
        self.match_correction = match_correction

    def forward(self, current, initial, observed_t1, full_t1):
        query = self.flair_encoder(initial)
        target = self.flair_encoder(current)
        key = self.t1_encoder(observed_t1)
        values = self.value(self.t1_encoder(full_t1))
        scores = (query.unsqueeze(2) * self.neighborhoods(key)).sum(1) * query.shape[1] ** -0.5
        valid = self.neighborhoods(torch.ones_like(full_t1[:1]))[:, 0].bool()
        scores = scores.masked_fill(~valid, -torch.inf)
        weights = torch.cat((scores, self.null_logit.expand_as(scores[:, :1])), 1).softmax(1)
        support = weights[:, :-1].sum(1, keepdim=True)
        soft = (weights[:, None, :-1] * self.neighborhoods(values)).sum(2)
        matched = (1 - self.match_correction) * support * values + self.match_correction * soft
        return target, matched, weights


class GatedRefinement(_RefinementParameters):

    def __init__(self, match_width, channels, detail_gate, injection_scale=0.1):
        super().__init__(match_width, channels, detail_gate)
        self.reference_projection = nn.Conv2d(match_width, channels, 1, bias=False)
        self.injection_scale = injection_scale

    def forward(self, current, structure, target, matched, support):
        skip = self.encoder(torch.cat((current, structure), 1))
        h, w = skip.shape[-2:]
        padded = F.pad(skip, (0, w % 2, 0, h % 2), mode='replicate')
        features = self.decoder(skip + self.coarse(padded)[..., :h, :w])
        gate = self.t1_gate(torch.cat((target, matched, support), 1)) if self.detail_gate else 0.5
        features = features + self.injection_scale * gate * self.reference_projection(matched)
        return self.flair_out(features) + self.guided_out(features * gate)


class MGNetStage(_InitialStage):

    def __init__(self, width, window, graph_step, detail_width, detail_gate,
                 match_correction, injection_scale):
        super().__init__(width, window, graph_step, detail_width, detail_gate)
        self.match = LocalCrossModalAttention(width, window, match_correction)
        self.detail = GatedRefinement(width, detail_width, detail_gate, injection_scale)

    def forward(self, current, initial, mask, t1, observed_t1):
        target, matched, weights = self.match(current, initial, observed_t1, t1)
        support = weights[:, :-1].sum(1, keepdim=True)
        structure = current - self.graph_step * self.graph(current, target, matched, support)
        residual = self.detail(current, structure, target, matched, support)
        return self.dc(structure + residual, initial, mask)


class MGNet(nn.Module):
    """Map zero-filled FLAIR, a Cartesian mask and a full T1 image to FLAIR.

    Both images have shape (batch, 1, height, width) and real-valued intensities.
    Stages have independent parameters. EIS reuses the network across passes.
    """

    def __init__(self, stages=3, width=8, window=5, graph_step=0.125,
                 detail_width=32, detail_gate=True, match_correction=0.1,
                 injection_scale=0.1, seed=30):
        super().__init__()
        if stages < 1:
            raise ValueError("at least one reconstruction stage is required")
        self.inm = FlairInitialization()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            # Preserve the two-step initialization order used in the experiments.
            self.stages = nn.ModuleList(
                _InitialStage(width, window, graph_step, detail_width, detail_gate)
                for _ in range(stages)
            )
            initial = self.state_dict()
            self.stages = nn.ModuleList(
                MGNetStage(width, window, graph_step, detail_width, detail_gate,
                           match_correction, injection_scale)
                for _ in range(stages)
            )
            self.load_state_dict({**self.state_dict(), **initial}, strict=True)

    def forward(self, x0, mask, reference):
        current, mask = self.inm(x0, mask, reference)
        observed = initialize(A(reference, mask))
        for stage in self.stages:
            current = stage(current, x0, mask, reference, observed)
        return current
