#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  7 16:18:05 2023

@author: ubuntu
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class resample(nn.Module):
    """offset"""

    def __init__(self, **kwargs):
        """Init"""

        super(resample, self).__init__(**kwargs)

    def forward(self, inputs):

        offsets = inputs[0]
        inputs = inputs[1]

        b, c, h, w = inputs.shape

        grid = torch.meshgrid(
            torch.arange(h, device=inputs.device), torch.arange(w, device=inputs.device), indexing='ij'
        )
        grid = torch.stack(grid, axis=-1)
        grid = grid.to(dtype=offsets.dtype)

        # offsets are (row, col) pixel offsets
        coords = offsets + grid

        # grid_sample expects (x, y) and normalized coordinates
        grid = torch.stack((2*coords[..., 1]/(w-1)-1, 2*coords[..., 0]/(h-1)-1), axis=-1)

        # grid_sample(..., padding_mode='border') is equivalent to clipping
        # the coordinates to [0, input_size-1] before bilinear interpolation
        x_offset = F.grid_sample(inputs, grid, mode='bilinear', padding_mode='border', align_corners=True)

        self.out_size = x_offset.shape

        return x_offset
