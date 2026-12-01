#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 18 16:21:07 2022

@author: ubuntu

PyTorch version of standard_FR_test_ani_gaussian.py (QB only).

The original FR test used FusionNet; this version uses PNN (the only fusion
method ported here). It performs full-resolution fusion on the PAN grid:
input = registered MSI (reg_msi) + original PAN (ori_pan), output at the
PAN resolution (9560x9560 for QB).
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # use GPU 1

import numpy as np
import cv2
import scipy.io as sio
from methods.PNN1 import PNN

# make the relative paths below independent of the launch directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))
###############################################################################
save_dir = './FR_fusion_resuts/QB/ani_gaussian/PNN/'
if not os.path.isdir(save_dir):
    os.makedirs(save_dir)

used_hs = np.float64(np.load('./ani_gaussian/reg_m/reg_msi.npy'))
used_rgb = np.float64(np.load('./ani_gaussian/reg_m/ori_pan.npy'))
used_rgb = used_rgb[:, :, :1]

print(used_hs.shape, used_rgb.shape)

stride = 8
epoch = 50
st = 1
ratio = 4

sk = np.load('./ani_gaussian/reg_m/C.npy')

test_label = PNN(used_rgb, used_hs, stride, epoch, sk, st, sdir=save_dir)
rec = test_label
cv2.imwrite(save_dir + 'PNN.tif', np.uint8(test_label[:, :, :3]))

sio.savemat(save_dir + 'rec_hrhs.mat', {'hrhs': np.uint8(test_label)})
