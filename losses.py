#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from math import exp
import torch
from torch.autograd import Variable
import torch.nn.functional as F


def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [exp(-((x - window_size // 2) ** 2) / float(2 * sigma ** 2)) for x in range(window_size)]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def training_ssim(image, target):
    channels = image.shape[0]
    axis = torch.arange(-5, 6, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    kernel = kernel / kernel.sum()
    horizontal = kernel[None, None, None, :].expand(channels, 1, 1, 11)
    vertical = kernel[None, None, :, None].expand(channels, 1, 11, 1)

    def smooth(x):
        x = F.conv2d(x[None], horizontal, padding=(0, 5), groups=channels)
        return F.conv2d(x, vertical, padding=(5, 0), groups=channels)[0]

    mean_image = smooth(image)
    mean_target = smooth(target)
    variance_image = smooth(image.square()) - mean_image.square()
    variance_target = smooth(target.square()) - mean_target.square()
    covariance = smooth(image * target) - mean_image * mean_target
    score = (
        (2 * mean_image * mean_target + 0.01 ** 2)
        * (2 * covariance + 0.03 ** 2)
        / (
            (mean_image.square() + mean_target.square() + 0.01 ** 2)
            * (variance_image + variance_target + 0.03 ** 2)
        )
    )
    return score.mean()
