# -*- coding: utf-8 -*-
"""
PyTorch reimplementation of tf.image.ssim (Gaussian 11x11 window, sigma=1.5,
VALID convolution, k1=0.01, k2=0.03).
"""
import torch
import torch.nn.functional as F


def _fspecial_gauss(size, sigma):

    coords = torch.arange(size, dtype=torch.float32) - (size-1)/2.0
    g = -0.5*torch.square(coords)/(sigma**2)
    g = g.reshape(1, -1) + g.reshape(-1, 1)
    g = g.reshape(1, -1)
    g = torch.softmax(g, dim=-1)
    return g.reshape(size, size)


def ssim(img1, img2, max_val=1.0):
    """img1, img2: (b, c, h, w). Returns the same scalar as tf.image.ssim(...).mean()"""

    filter_size = 11
    filter_sigma = 1.5
    k1 = 0.01
    k2 = 0.03

    b, c, h, w = img1.shape

    kernel = _fspecial_gauss(filter_size, filter_sigma)
    kernel = kernel.reshape(1, 1, filter_size, filter_size)
    kernel = kernel.repeat(c, 1, 1, 1).to(img1.device, img1.dtype)

    def reducer(x):
        return F.conv2d(x, kernel, stride=1, padding=0, groups=c)

    c1 = (k1*max_val)**2
    c2 = (k2*max_val)**2

    mean0 = reducer(img1)
    mean1 = reducer(img2)
    num0 = mean0*mean1*2.0
    den0 = torch.square(mean0) + torch.square(mean1)
    luminance = (num0 + c1)/(den0 + c1)

    num1 = reducer(img1*img2)*2.0
    den1 = reducer(torch.square(img1) + torch.square(img2))
    cs = (num1 - num0 + c2)/(den1 - den0 + c2)

    return torch.mean(luminance*cs)
