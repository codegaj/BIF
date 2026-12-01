#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 18 16:21:07 2022

@author: ubuntu

PyTorch version of standard_RR_test_ani_gaussian.py.
Only the PNN fusion method is ported (methods/PNN1.py); the other fusion
methods and metrics.py are not included.

Inputs are the registered PAN and the original MSI from the PyTorch BIF reg_p
run (ani_gaussian/reg_p). Results are written to
RR_fusion_resuts/QB/ani_gaussian/PNN/.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # use GPU 0

import numpy as np
import cv2
import scipy.io as sio
from methods.PNN1 import PNN
from methods.utils1 import downgrade_images_bk

# make the relative paths below independent of the launch directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))
###############################################################################
save_dir = './RR_fusion_resuts/QB/ani_gaussian/PNN/'
if not os.path.isdir(save_dir):
    os.makedirs(save_dir)

used_hs = np.float64(np.load('./ani_gaussian/reg_p/ori_msi.npy'))
used_rgb = np.float64(np.load('./ani_gaussian/reg_p/reg_pan.npy'))

print(used_hs.shape, used_rgb.shape)

stride = 4
epoch = 50
st = 1
ratio = 4

sk = np.load('./ani_gaussian/reg_p/C.npy')
used_lrhs, used_hrms = downgrade_images_bk(used_hs, used_rgb, sk, ratio, st)

test_label = PNN(used_hrms, used_lrhs, stride, epoch, sk, st, hrhs=used_hs, sdir=save_dir)
rec = test_label
cv2.imwrite(save_dir + 'PNN.tif', np.uint8(test_label[:, :, :3]))

sio.savemat(save_dir + 'rec_hrhs.mat', {'hrhs': np.uint8(test_label)})
sio.savemat(save_dir + 'val_hrhs.mat', {'hrhs': np.uint8(used_hs * 255)})
