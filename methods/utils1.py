# -*- coding: utf-8 -*-
"""
License: MIT
@author: gaj
E-mail: anjing_guo@hnu.edu.cn

Numpy helpers needed by the core PNN fusion test.
"""

import numpy as np
from scipy.ndimage import convolve
from tqdm import tqdm


def downgrade_images_bk(I_MS, I_PAN, sk, scale, start_point=0):

    lrhs = I_MS
    hrms = I_PAN

    B = sk

    M, N, c = hrms.shape
    m, n, C = lrhs.shape

    used_hrms = []
    print('downsampling hrms')
    for i in tqdm(range(c)):
        temp_hrms = convolve(hrms[:, :, i], B, mode='reflect')
        temp_hrms = np.expand_dims(temp_hrms, -1)
        used_hrms.append(temp_hrms)

    used_hrms = np.concatenate(used_hrms, axis=-1)
    used_hrms = used_hrms[start_point::scale, start_point::scale]

    used_lrhs = []
    print('downsampling lrhs')
    for i in tqdm(range(C)):
        temp_lrhs = convolve(lrhs[:, :, i], B, mode='reflect')
        temp_lrhs = np.expand_dims(temp_lrhs, -1)
        used_lrhs.append(temp_lrhs)

    used_lrhs = np.concatenate(used_lrhs, axis=-1)
    used_lrhs = used_lrhs[start_point::scale, start_point::scale]

    train_lrhs = used_lrhs[:, :, :]
    train_hrms = used_hrms[:, :, :]

    return train_lrhs, train_hrms
