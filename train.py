import argparse
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import lpips
import torch
from torch.nn import functional as F

from data import load_scene, projected_gray, save_image
from model import ThermalGaussians, ThermalField, Sensor, material_groups, temperature_edges
from losses import training_ssim, ssim
from physir_beer_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def render(view, g, field, sensor):
    screen = torch.zeros_like(g.get_xyz, requires_grad=True) + 0
    if torch.is_grad_enabled():
        screen.retain_grad()
    # Channel 1 carries the residual transmittance for the background radiance.
    settings = GaussianRasterizationSettings(
        image_height=view.image_height,
        image_width=view.image_width,
        tanfovx=math.tan(view.FoVx / 2),
        tanfovy=math.tan(view.FoVy / 2),
        bg=g.get_xyz.new_tensor([0.0, 1.0, 0.0]),
        scale_modifier=1.0,
        viewmatrix=view.world_view_transform,
        projmatrix=view.full_proj_transform,
        sh_degree=0,
        campos=view.camera_center,
        prefiltered=False,
        debug=False,
    )
    incident = field.incident(view, g)
    zero = torch.zeros_like(incident)
    accumulated, radii, _ = GaussianRasterizer(settings)(
        means3D=g.get_xyz,
        means2D=screen,
        shs=None,
        colors_precomp=torch.cat((incident, zero, zero), dim=1),
        opacities=g.optical_thickness,
        scales=g.get_scaling,
        rotations=g.get_rotation,
        cov3D_precomp=None,
    )
    background = F.softplus(field.background_raw)
    image = sensor(accumulated[:1] + accumulated[1:2] * background)
    return image, screen, radii


@torch.no_grad()
def initialize(data, field, g, initial_alpha):
    train = data.cameras["train"]
    g.create_from_pcd(data.point_cloud, data.extent)
    g._opacity.fill_(math.log(initial_alpha / (1 - initial_alpha)))
    gray = projected_gray(data, g.get_xyz)
    environment = field.band(field.environment_temperature)
    radiance = (gray + field.radiance_offset) * field.radiance_scale
    temperature = field.band.inverse(
        (radiance - (1 - field.emissivity[0]) * environment) / field.emissivity[0]
    )
    g.initialize(temperature, torch.zeros(len(gray), device="cuda", dtype=torch.long))
    g.equilibrium.copy_((temperature - field.environment_temperature) / 100.0)
    fraction = math.log(0.5 / field.tau_min) / math.log(field.tau_max / field.tau_min)
    g.tau_raw.fill_(math.log(fraction / (1 - fraction)))
    border_medians = []
    for view in train:
        a = view.original_image[0]
        border_medians.append(torch.cat((a[0], a[-1], a[:, 0], a[:, -1])).median())
    bg = torch.stack(border_medians).median().cuda() + field.radiance_offset
    field.background_raw.copy_(torch.log(torch.expm1(bg)))


@torch.no_grad()
def initialize_from_tracks(data, field, g):
    """Initialize reference and equilibrium temperatures from training tracks."""
    train = {v.image_name: v for v in data.cameras["train"]}
    observations = [[] for _ in data.point_cloud.points]
    for camera in data.extrinsics.values():
        filename = camera.name.rsplit("_", 1)[-1]
        if filename not in train:
            continue
        view = train[filename]
        x, y = np.rint(camera.xys - 0.5).astype(int).T
        matched = (
            (camera.point3D_ids >= 0)
            & (x >= 0)
            & (y >= 0)
            & (x < view.image_width)
            & (y < view.image_height)
        )
        level = (view.original_image[0].numpy()[y[matched], x[matched]] * 255).round().astype(int)
        for identifier, pixel in zip(camera.point3D_ids[matched], level):
            observations[data.point_rows[identifier]].append((float(view.fid), pixel))

    gray = torch.arange(256, device=field.emissivity.device) / 255.0
    radiance = (gray + field.radiance_offset) * field.radiance_scale
    ambient = field.band(field.environment_temperature)
    temperatures = (
        field.band.inverse((radiance - (1 - field.emissivity[0]) * ambient) / field.emissivity[0])
        .cpu()
        .numpy()
    )
    rows, reference, equilibrium = [], [], []
    for i, track in enumerate(observations):
        if len(track) < 8:
            continue
        times, levels = np.asarray(track).T
        if np.ptp(times) < 0.4:
            continue
        decay = np.exp(-times / 0.5)
        design = np.stack((decay, 1 - decay), axis=1)
        t0, eq = np.linalg.lstsq(design, temperatures[levels.astype(int)], rcond=None)[0]
        rows.append(i)
        reference.append(t0)
        equilibrium.append(eq)
    t0 = g.temperature_raw.new_tensor(reference)[:, None]
    eq = g.equilibrium.new_tensor(equilibrium)[:, None]
    g.temperature_raw[rows] = torch.logit(((t0 - 250.0) / 200.0).clamp(0.001, 0.999))
    g.equilibrium[rows] = (eq - field.environment_temperature) / 100.0
    return len(rows)


def train_model(data, g, field, sensor, shared, groups, rates, steps):
    end_growth = steps // 2
    train = data.cameras["train"]
    stack, edges = [], None
    for view in train:
        view.load2device()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for iteration in range(1, steps + 1):
        if not stack:
            stack = train.copy()
            random.shuffle(stack)
        view = stack.pop()
        image, screen, radii = render(view, g, field, sensor)
        y, gt = image[:1], view.original_image
        smooth = ((y[:, 1:] - y[:, :-1]).abs().sum() + (y[:, :, 1:] - y[:, :, :-1]).abs().sum()) / (
            2 * y.numel()
        )
        loss = (
            (y - gt).abs().mean()
            + 0.2 * (1 - training_ssim(y, gt))
            + 0.05 * smooth
            + 0.05 * field.emissivity_prior()
            + 1e-6 * (100 * field.forcing * field.frequencies.repeat(2)).square().sum()
            + 1e-8 * g.mode_weights.abs().sum()
        )
        if edges is not None:
            left, right, weight = edges
            t = field.temperature(g, view.fid)[:, 0]
            loss = loss + 0.01 * (weight * (t[left] - t[right]).abs()).mean()
        loss.backward()
        with torch.no_grad():
            if iteration < end_growth:
                visible = radii > 0
                g.max_radii2D[visible] = torch.maximum(g.max_radii2D[visible], radii[visible])
                g.add_densification_stats(screen, visible)
            g.optimizer.step()
            shared.step()
            g.optimizer.zero_grad(set_to_none=True)
            shared.zero_grad(set_to_none=True)
            cosine = (1 + math.cos(math.pi * iteration / steps)) / 2
            for group, rate in zip(groups, rates):
                group["lr"] = 1.6e-6 + (rate - 1.6e-6) * cosine
            grow = 500 < iteration < end_growth and iteration % 100 == 0
            if grow:
                g.densify_and_prune(0.0002, 0.005, data.extent, 20 if iteration > 3000 else None)
            if iteration < end_growth and iteration % 3000 == 0:
                g.reset_opacity()
            if iteration == 500:
                for camera in train:
                    camera.load2device("cpu")
                gray = projected_gray(data, g.get_xyz)
                for camera in train:
                    camera.load2device()
                g.material_index = material_groups(g, gray, data.extent, 16)
                field.material_raw.requires_grad_(True)
            if iteration >= 500 and (grow or iteration % 500 == 0):
                edges = temperature_edges(g)
        if iteration % 100 == 0 or iteration == steps:
            print(
                iteration, len(g.get_xyz), float(loss), round(time.perf_counter() - start, 2), flush=True
            )
    torch.cuda.synchronize()


@torch.no_grad()
def evaluate(data, g, field, sensor, output):
    network = lpips.LPIPS(net="vgg").cpu().eval()
    folder = output / "renders"
    folder.mkdir(exist_ok=True)
    scores = []
    for view in data.cameras["held"]:
        view.load2device()
        pred = render(view, g, field, sensor)[0]
        path = folder / view.image_name
        save_image(path, pred)
        view.load2device("cpu")
        with Image.open(path) as im:
            pred = torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].float() / 255
        gt = view.original_image
        gt = gt.permute(1, 2, 0).expand(-1, -1, 3).contiguous().permute(2, 0, 1)[None]
        scores.append(
            dict(
                filename=view.image_name,
                PSNR=float(-10 * (pred - gt).square().mean().log10()),
                SSIM=float(ssim(pred, gt)),
                LPIPS=float(network(pred, gt)),
            )
        )
    mean = {k: float(np.mean([r[k] for r in scores])) for k in ("PSNR", "SSIM", "LPIPS")}
    (output / "metrics.json").write_text(json.dumps(dict(mean=mean, views=scores), indent=2) + "\n")
    return mean


def run(source, output, steps, evaluate_only):
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    data = load_scene(source)
    interval = float(np.median(np.diff([float(v.fid) for v in data.cameras["train"]])))
    bounds = [data.metadata[k] + 273.15 for k in ("min_value", "max_value")]
    field = ThermalField(data.extent, bounds, data.metadata["T_env"] + 273.15, True, interval).cuda()
    sensor = Sensor(field.radiance_offset).cuda()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.pt"
    if evaluate_only:
        state = torch.load(checkpoint, map_location="cpu")
        g = ThermalGaussians.from_state(state["gaussians"])
        field.load_state_dict(state["field"])
        sensor.load_state_dict({k: state["sensor"][k] for k in sensor.state_dict()})
    else:
        g = ThermalGaussians()
        initialize(data, field, g, 0.4)
        initialize_from_tracks(data, field, g)
        opt = SimpleNamespace(
            feature_lr=0.0025,
            opacity_lr=0.05,
            scaling_lr=0.001,
            rotation_lr=0.001,
            position_lr_init=0.00016,
            percent_dense=0.01,
        )
        g.training_setup(opt)
        shared = torch.optim.Adam(list(field.parameters()) + list(sensor.parameters()), lr=0.001)
        groups = g.optimizer.param_groups + shared.param_groups
        rates = [group["lr"] for group in groups]
        field.material_raw.requires_grad_(False)
        train_model(data, g, field, sensor, shared, groups, rates, steps)
        torch.save(
            dict(gaussians=g.state(), field=field.state_dict(), sensor=sensor.state_dict()), checkpoint
        )
    return evaluate(data, g, field, sensor, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--scene")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    scenes = [args.scene] if args.scene else sorted(p.parent.name for p in args.data.glob("*/thermal"))
    if not scenes:
        parser.error("--data must point to the RHD root containing <scene>/thermal")
    results = {}
    for name in scenes:
        results[name] = run(
            args.data / name / "thermal", args.output / name, args.steps, args.evaluate_only
        )
        print(name, results[name], flush=True)
    mean = {k: float(np.mean([r[k] for r in results.values()])) for k in ("PSNR", "SSIM", "LPIPS")}
    (args.output / "summary.json").write_text(
        json.dumps(dict(scenes=results, mean=mean), indent=2) + "\n"
    )
    print(mean)


if __name__ == "__main__":
    main()
