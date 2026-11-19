import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from camera import Camera, focal2fov
from colmap import qvec2rotmat, read_extrinsics_binary, read_intrinsics_binary


def timestamp(name):
    s = Path(name).stem
    return int(s[:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:6]) + int(s[6:9]) / 1000


def load_scene(source):
    sparse = source / "sparse/0"
    extrinsics = read_extrinsics_binary(sparse / "images.bin")
    intrinsics = read_intrinsics_binary(sparse / "cameras.bin")
    cameras = {v.name.rsplit("_", 1)[-1]: v for v in extrinsics.values()}
    names = sorted(cameras.keys() & {p.name for p in (source / "images").glob("*.png")}, key=timestamp)
    cut = 4 * len(names) // 5
    t0 = timestamp(names[0])
    duration = timestamp(names[cut - 1]) - t0
    views = []
    for i, name in enumerate(names):
        extr = cameras[name]
        intr = intrinsics[extr.camera_id]
        fx = intr.params[0]
        fy = intr.params[1] if intr.model == "PINHOLE" else fx
        with Image.open(source / "images" / name) as im:
            pixels = np.asarray(im.convert("RGB")).copy()
        image = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
        view = Camera(
            intr.id,
            qvec2rotmat(extr.qvec).T,
            extr.tvec,
            focal2fov(fx, intr.width),
            focal2fov(fy, intr.height),
            image,
            None,
            name,
            i,
            data_device="cpu",
            fid=(timestamp(name) - t0) / duration,
        )
        view.original_image = view.original_image[:1].contiguous()
        views.append(view)
    centers = np.stack([-v.R @ v.T for v in views[:cut]])
    extent = float(1.1 * np.linalg.norm(centers - centers.mean(0), axis=1).max())

    record = struct.Struct("<QdddBBBdQ")
    with (sparse / "points3D.bin").open("rb") as stream:
        (count,) = struct.unpack("<Q", stream.read(8))
        points = np.empty((count, 3), dtype=np.float32, order="F")
        colors = np.empty((count, 3), dtype=np.float64, order="F")
        point_rows = {}
        for i in range(count):
            entry = record.unpack(stream.read(record.size))
            point_rows[entry[0]] = i
            points[i] = entry[1:4]
            colors[i] = entry[4:7]
            stream.seek(8 * entry[-1], 1)
    return SimpleNamespace(
        cameras={"train": views[:cut], "held": views[cut:]},
        extent=extent,
        point_cloud=SimpleNamespace(points=points, colors=colors / 255.0),
        extrinsics=extrinsics,
        point_rows=point_rows,
        metadata=json.loads((source / "info.json").read_text()),
    )


@torch.no_grad()
def projected_gray(data, xyz):
    sums = xyz.new_zeros(len(xyz), 1)
    counts = torch.zeros_like(sums)
    points = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=1)
    for index in np.linspace(
        0, len(data.cameras["train"]) - 1, min(24, len(data.cameras["train"])), dtype=int
    ):
        view = data.cameras["train"][index]
        view.load2device()
        clip = points @ view.full_proj_transform
        xy = clip[:, :2] / clip[:, 3:4]
        mask = (clip[:, 3] > 0.2) & (xy.abs() < 1).all(dim=-1)
        uv = (
            ((xy[mask] + 1) / 2 * xyz.new_tensor([view.image_width - 1, view.image_height - 1]))
            .round()
            .long()
        )
        sums[mask, 0] += view.original_image[:, uv[:, 1], uv[:, 0]].mean(0)
        counts[mask] += 1
        view.load2device("cpu")
    initial = sums / counts.clamp_min(1)
    initial[counts == 0] = (
        torch.stack([c.original_image.mean() for c in data.cameras["train"]]).mean().cuda()
    )
    return initial


def save_image(path, pixels):
    array = (pixels.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(array).save(path)
