import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from geometry import GaussianModel, PhysicalGaussians, build_rotation
from harmonics import eval_sh


def planck_integral(temperature, wavelength):
    # Wavelengths are expressed in micrometres.
    c1 = 2 * 6.62607015e-34 * 299792458.0 ** 2 * 1e24
    c2 = 6.62607015e-34 * 299792458.0 / 1.380649e-23 * 1e6
    return torch.trapz(
        c1 / wavelength ** 5 / torch.expm1(c2 / (wavelength * temperature[..., None])), wavelength
    )


class BandLUT(nn.Module):
    def __init__(self, band_um=(7.5, 13.5)):
        super().__init__()
        temperatures = torch.linspace(150.0, 700.0, 11001, dtype=torch.float64)
        radiation = planck_integral(temperatures, torch.linspace(*band_um, 256, dtype=torch.float64))
        self.register_buffer("temperatures", temperatures.float())
        self.register_buffer("radiation", radiation.float())
        self.register_buffer("derivative", torch.gradient(radiation, spacing=(temperatures,))[0].float())
        self.register_buffer("wavelength", torch.linspace(*band_um, 256))

    def forward(self, temperature):
        x = (temperature - 150.0) / 0.05
        index = x.floor().long().clamp(0, len(self.radiation) - 2)
        result = torch.lerp(self.radiation[index], self.radiation[index + 1], x - index)
        outside = (temperature < self.temperatures[0]) | (temperature > self.temperatures[-1])
        if outside.any():
            result = result.clone()
            result[outside] = planck_integral(temperature[outside], self.wavelength)
        return result

    def inverse(self, radiation):
        index = torch.searchsorted(self.radiation, radiation.contiguous()).clamp(
            1, len(self.radiation) - 1
        )
        fraction = (radiation - self.radiation[index - 1]) / (
            self.radiation[index] - self.radiation[index - 1]
        )
        return torch.lerp(self.temperatures[index - 1], self.temperatures[index], fraction)


@torch.no_grad()
def material_groups(gaussians, initial_gray, extent, count=16):
    xyz = gaussians.get_xyz.detach().cpu().numpy()
    _, neighbors = cKDTree(xyz).query(xyz, k=16, workers=4)
    local = xyz[neighbors] - xyz[neighbors].mean(1, keepdims=True)
    _, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", local, local) / 16)
    normal = vectors[:, :, 0]
    # n n^T is invariant to the arbitrary eigenvector sign.
    tensor = np.einsum("ni,nj->nij", normal, normal)[:, np.triu_indices(3)[0], np.triu_indices(3)[1]]
    gray = initial_gray.cpu().numpy()[:, 0]
    contrast = gray - gray[neighbors].mean(1)
    scales = gaussians._scaling.detach().cpu().numpy()
    scale_center = np.median(scales, axis=0)
    scale_spread = np.maximum(
        np.percentile(scales, 75, axis=0) - np.percentile(scales, 25, axis=0), 1e-6
    )
    contrast_scale = float(np.sqrt(np.mean(contrast ** 2) + 1e-12))
    features = [
        0.5 * (xyz - xyz.mean(0)) / extent,
        tensor,
        0.2 * (scales - scale_center) / scale_spread,
        0.2 * contrast[:, None] / contrast_scale,
    ]
    features = np.concatenate(features, axis=1)
    features = torch.as_tensor(features, device="cuda", dtype=torch.float32)
    centers = [features[0]]
    for _ in range(1, count):
        distance = torch.cdist(features, torch.stack(centers)).square().min(1).values
        centers.append(features[distance.argmax()])
    centers = torch.stack(centers)
    for _ in range(20):
        labels = torch.cdist(features, centers).argmin(1)
        for k in range(count):
            selected = labels == k
            if selected.any():
                centers[k] = features[selected].mean(0)
    return labels


class ThermalGaussians(PhysicalGaussians):
    def __init__(self, rank=2):
        super().__init__(0)
        self.rank = rank
        self.extra_fields = ("temperature_raw", "tau_raw", "equilibrium", "mode_weights")

    def initialize(self, temperatures, labels):
        self.temperature_raw = nn.Parameter(
            torch.logit(((temperatures - 250.0) / 200.0).clamp(0.001, 0.999))
        )
        self.material_index = labels
        self.tau_raw = nn.Parameter(torch.zeros_like(temperatures))
        self.equilibrium = nn.Parameter(torch.zeros_like(temperatures))
        self.mode_weights = nn.Parameter(torch.randn(len(temperatures), self.rank, device="cuda") * 0.01)

    def training_setup(self, opt):
        GaussianModel.training_setup(self, opt)
        for name in self.extra_fields:
            self.optimizer.add_param_group(
                dict(params=[getattr(self, name)], lr=opt.feature_lr, name=name)
            )

    def _prune_optimizer(self, mask):
        self.material_index = self.material_index[mask]
        return super()._prune_optimizer(mask)

    def append_children(self, selected, xyz, scaling, repeats=1):
        labels = self.material_index[selected].repeat(repeats)
        super().append_children(selected, xyz, scaling, repeats)
        self.material_index = torch.cat([self.material_index, labels])

    @property
    def optical_thickness(self):
        return 1e-6 + F.softplus(self._opacity)

    def state(self):
        return dict(super().state(), material_index=self.material_index, temporal=True, rank=self.rank)

    @classmethod
    def from_state(cls, state):
        model = cls(state["rank"])
        for name, value in state["fields"].items():
            setattr(model, name, nn.Parameter(value.cuda()))
        model.material_index = state["material_index"].cuda()
        model.active_sh_degree = state["active_sh_degree"]
        model.max_radii2D = model._xyz.new_zeros(len(model._xyz))
        return model


class ThermalField(nn.Module):
    def __init__(
        self,
        extent,
        temperature_range,
        env_temperature=295.0,
        temporal=False,
        sampling_interval=0.01,
        materials=16,
        band_um=(7.5, 13.5),
        rank=2,
        bands=3,
    ):
        super().__init__()
        self.extent = extent
        self.temporal = temporal
        self.tau_min = sampling_interval
        self.tau_max = 3.0
        self.band = BandLUT(band_um)
        self.material_raw = nn.Parameter(torch.full((materials, 1), math.log(0.9 / 0.1)))
        self.environment_raw = nn.Parameter(torch.logit(torch.tensor((env_temperature - 250.0) / 200.0)))
        self.directional = nn.Parameter(torch.zeros(8))
        self.beta_raw = nn.Parameter(torch.tensor(-6.9))
        self.background_raw = nn.Parameter(torch.tensor(-7.0))
        lo, hi = map(torch.tensor, temperature_range)
        self.register_buffer("radiance_scale", self.band(hi) - self.band(lo))
        self.register_buffer("radiance_offset", self.band(lo) / self.radiance_scale)
        if temporal:
            frequencies = 2.0 ** torch.arange(bands) * (0.5 * math.pi)
            frequencies = frequencies * min(1.0, math.pi / (sampling_interval * float(frequencies[-1])))
            self.register_buffer("frequencies", frequencies)
            self.forcing = nn.Parameter(torch.randn(rank, 2 * bands) * 0.01)

    @property
    def environment_temperature(self):
        return 250.0 + 200.0 * self.environment_raw.sigmoid()

    @property
    def emissivity(self):
        return 0.05 + 0.94 * self.material_raw.sigmoid()

    def temperature(self, g, time):
        initial = 250.0 + 200.0 * g.temperature_raw.sigmoid()
        if not self.temporal:
            return initial
        tau = self.tau_min * (self.tau_max / self.tau_min) ** g.tau_raw.sigmoid()
        rate = 1 / tau
        decay = torch.exp(-time * rate)
        phase = time * self.frequencies
        denominator = rate.square() + self.frequencies.square()
        sine = (
            rate
            * (rate * phase.sin() - self.frequencies * phase.cos() + self.frequencies * decay)
            / denominator
        )
        cosine = (
            rate * (rate * phase.cos() + self.frequencies * phase.sin() - rate * decay) / denominator
        )
        response = torch.cat([sine, cosine], dim=-1)
        forcing = (g.mode_weights @ self.forcing * response).sum(-1, keepdim=True) * 100.0
        env = self.environment_temperature
        return env + (initial - env) * decay + 100.0 * g.equilibrium * (1 - decay) + forcing

    def incident(self, view, g):
        direction = view.camera_center[None] - g.get_xyz
        distance = direction.norm(dim=-1, keepdim=True)
        direction = F.normalize(direction, dim=-1)
        axes = build_rotation(g.get_rotation)
        normal = axes[torch.arange(len(axes), device="cuda"), :, g.get_scaling.argmin(-1)]
        normal = torch.where((normal * direction).sum(-1, keepdim=True) < 0, -normal, normal)
        coefficients = torch.cat(
            [self.directional.new_zeros(1), self.directional[:3] * (2 / 3), self.directional[3:] / 4]
        )
        directional = eval_sh(2, coefficients[None, None].expand(len(normal), 1, 9), normal)
        ambient = self.band(self.environment_temperature) / self.radiance_scale + directional
        emission = self.band(self.temperature(g, view.fid)) / self.radiance_scale
        epsilon = self.emissivity[g.material_index]
        radiance = epsilon * emission + (1 - epsilon) * ambient
        return torch.exp(-F.softplus(self.beta_raw) * distance / self.extent) * radiance

    def emissivity_prior(self):
        residual = (1 - self.emissivity - 0.05).clamp_min(0)
        return F.smooth_l1_loss(residual, torch.zeros_like(residual))


class Sensor(nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.raw_response = nn.Parameter(torch.zeros(8))
        self.log_gain = nn.Parameter(torch.tensor(0.0))
        self.bias = nn.Parameter(-offset.detach().clone())

    def response(self, image):
        increments = F.softplus(self.raw_response)
        knots = torch.cat((increments.new_zeros(1), increments.cumsum(0) / increments.sum()))
        coord = image * len(increments)
        index = coord.floor().long().clamp(0, len(increments) - 1)
        fraction = coord - index
        return knots[index] * (1 - fraction) + knots[index + 1] * fraction

    def forward(self, radiance):
        value = self.response((self.log_gain.exp() * radiance + self.bias)[0])
        return value[None].expand(3, -1, -1).contiguous()


@torch.no_grad()
def temperature_edges(g):
    xyz = g.get_xyz.detach().cpu().numpy()
    distances, neighbors = cKDTree(xyz).query(xyz, k=5, workers=4)
    left = torch.arange(len(xyz), device="cuda")[:, None].expand(-1, 4).reshape(-1)
    right = torch.as_tensor(neighbors[:, 1:].reshape(-1), device="cuda")
    distance = torch.as_tensor(distances[:, 1:].reshape(-1), device="cuda", dtype=torch.float32)
    axes = build_rotation(g.get_rotation)
    normal = axes[torch.arange(len(axes), device="cuda"), :, g.get_scaling.argmin(-1)]
    alignment = (normal[left] * normal[right]).sum(-1).abs()
    keep = (g.material_index[left] == g.material_index[right]) & (alignment > 0.8)
    weights = torch.exp(-distance / float(np.median(distances[:, -1]))) * alignment ** 4
    return left[keep], right[keep], weights[keep]
