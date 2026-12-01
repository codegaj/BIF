# -*- coding: utf-8 -*-
"""
License: MIT
@author: gaj
E-mail: anjing_guo@hnu.edu.cn
Code Reference: https://github.com/sergiovitale/pansharpening-cnn-python-version
Paper References:
    Masi G, Cozzolino D, Verdoliva L, et al. Pansharpening by convolutional neural networks
    [J]. Remote Sensing, 2016, 8(7): 594.

PyTorch implementation of methods/PNN1.py (the PNN variant imported by
standard_RR_test_ani_gaussian.py). Only the sk-provided path is implemented.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import random
import gc
from tqdm import tqdm
from .utils1 import downgrade_images_bk

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def psnr(y_true, y_pred):
    """Peak signal-to-noise ratio averaged over samples and channels."""
    mse = torch.mean((y_true*255 - y_pred*255)**2, dim=(1, 2, 3))
    return torch.mean(20 * torch.log10(255 / torch.sqrt(mse)))


class tf_interp23(nn.Module):
    """PyTorch version of the original Keras layer tf_interp23."""

    def __init__(self,
                 **kwargs):
        super(tf_interp23, self).__init__(**kwargs)

        basecoeff = np.array([[-4.63495665e-03, -3.63442646e-03, 3.84904063e-18,
                               5.76678319e-03, 1.08358664e-02, 1.01980790e-02,
                               -9.31747402e-18, -1.75033181e-02, -3.17660068e-02,
                               -2.84531643e-02, 1.85181518e-17, 4.42450253e-02,
                               7.71733386e-02, 6.70554910e-02, -2.85299239e-17,
                               -1.01548683e-01, -1.78708388e-01, -1.60004642e-01,
                               3.61741232e-17, 2.87940558e-01, 6.25431459e-01,
                               8.97067600e-01, 1.00107877e+00, 8.97067600e-01,
                               6.25431459e-01, 2.87940558e-01, 3.61741232e-17,
                               -1.60004642e-01, -1.78708388e-01, -1.01548683e-01,
                               -2.85299239e-17, 6.70554910e-02, 7.71733386e-02,
                               4.42450253e-02, 1.85181518e-17, -2.84531643e-02,
                               -3.17660068e-02, -1.75033181e-02, -9.31747402e-18,
                               1.01980790e-02, 1.08358664e-02, 5.76678319e-03,
                               3.84904063e-18, -3.63442646e-03, -4.63495665e-03]])

        basecoeff = basecoeff[:, 10:-10]

        coeff = np.dot(basecoeff.T, basecoeff)

        coeff = torch.from_numpy(coeff).float()
        coeff = coeff.view(1, 1, coeff.shape[0], coeff.shape[1])
        self.register_buffer('coeff', coeff)

    def forward(self, inputs):
        # inputs: (B, C, H, W)
        b, c, h, w = inputs.shape

        # zero insertion at [0::4, 0::4], equivalent to the original Keras unpool
        temp = torch.zeros((b, c, 4*h, 4*w), dtype=inputs.dtype, device=inputs.device)
        temp[:, :, 0::4, 0::4] = inputs

        coeff = self.coeff.repeat(c, 1, 1, 1)
        temp = F.conv2d(temp, coeff, stride=1, padding=12, groups=c)

        return temp


class pnn_net(nn.Module):

    def __init__(self, lrhs_size=(16, 16, 4), hrms_size=(64, 64, 1)):
        super(pnn_net, self).__init__()

        self.tf_interp23 = tf_interp23()
        self.conv1 = nn.Conv2d(lrhs_size[2] + hrms_size[2], 64, (9, 9), stride=1, padding=4)
        self.conv2 = nn.Conv2d(64, 32, (5, 5), stride=1, padding=2)
        self.conv3 = nn.Conv2d(32, lrhs_size[2], (5, 5), stride=1, padding=2)

        # Keras Conv2D defaults: glorot_uniform kernel, zero bias
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, lrhs_inputs, hrms_inputs):

        lrhs_inputs1 = self.tf_interp23(lrhs_inputs)

        mixed = torch.cat([lrhs_inputs1, hrms_inputs], dim=1)

        mixed1 = F.relu(self.conv1(mixed))
        mixed1 = F.relu(self.conv2(mixed1))
        c6 = F.relu(self.conv3(mixed1))

        return c6


def evaluate_psnr(model, lrhs_all, hrms_all, hrhs_all, batch_size=32):

    model.eval()
    n = lrhs_all.shape[0]
    if n == 0:
        return 0.0

    total = 0.0
    with torch.no_grad():
        for b in range(0, n, batch_size):
            lrhs_b = torch.from_numpy(lrhs_all[b:b + batch_size]).permute(0, 3, 1, 2).float().to(device)
            hrms_b = torch.from_numpy(hrms_all[b:b + batch_size]).permute(0, 3, 1, 2).float().to(device)
            hrhs_b = torch.from_numpy(hrhs_all[b:b + batch_size]).permute(0, 3, 1, 2).float().to(device)

            fake = model(lrhs_b, hrms_b)
            total += psnr(hrhs_b, fake).item() * lrhs_b.shape[0]

    return total / n


def PNN(hrms, lrhs, stride, epoch, sk=None, st=0, sensor=None, hrhs=None, sdir='./'):
    """
    this is an zero-shot learning method with deep learning (PNN)
    hrms: numpy array with MXNXc
    lrhs: numpy array with mxnxC
    """

    M, N, c = hrms.shape
    m, n, C = lrhs.shape

    training_size = 64  # training patch size
    testing_size = 64  # testing patch size
    reconstructing_size = 24  # reconstructing patch size
    left_pad = (testing_size - reconstructing_size) // 2

    ratio = int(np.round(M / m))

    print('get sharpening ratio: ', ratio)
    assert int(np.round(M / m)) == int(np.round(N / n))

    if hrhs is None:

        train_hrhs_all = []
        train_hrms_all = []
        train_lrhs_all = []

    else:

        train_hrhs_all = []
        train_hrms_all = []
        train_lrhs_all = []

        valid_hrhs_all = []
        valid_hrms_all = []
        valid_lrhs_all = []

        valid_hrhs = hrhs
        valid_lrhs = lrhs
        valid_hrms = hrms

        for j in range(0, valid_hrms.shape[0] - training_size - 1, training_size):
            for k in range(0, valid_hrms.shape[1] - training_size - 1, training_size):

                temp_hrhs = valid_hrhs[j:j + training_size, k:k + training_size, :]
                temp_hrms = valid_hrms[j:j + training_size, k:k + training_size, :]
                temp_lrhs = valid_lrhs[int(j / ratio):int((j + training_size) / ratio),
                                        int(k / ratio):int((k + training_size) / ratio), :]

                valid_hrhs_all.append(temp_hrhs)
                valid_hrms_all.append(temp_hrms)
                valid_lrhs_all.append(temp_lrhs)

        valid_hrhs_all = np.array(valid_hrhs_all, dtype='float16')
        valid_hrms_all = np.array(valid_hrms_all, dtype='float16')
        valid_lrhs_all = np.array(valid_lrhs_all, dtype='float16')

    used_hrhs = lrhs
    used_lrhs = lrhs

    if sk is None:
        raise NotImplementedError('Only the sk-provided (downgrade_images_bk) path is implemented.')
    else:
        used_lrhs, used_hrms = downgrade_images_bk(used_lrhs, hrms, sk, ratio, st)

    print(used_lrhs.shape, used_hrms.shape)

    """crop images"""
    print('croping images...')

    for j in range(0, used_hrms.shape[0] - training_size, stride):
        for k in range(0, used_hrms.shape[1] - training_size, stride):

            temp_hrhs = used_hrhs[j:j + training_size, k:k + training_size, :]
            temp_hrms = used_hrms[j:j + training_size, k:k + training_size, :]
            temp_lrhs = used_lrhs[int(j / ratio):int((j + training_size) / ratio),
                                   int(k / ratio):int((k + training_size) / ratio), :]

            train_hrhs_all.append(temp_hrhs)
            train_hrms_all.append(temp_hrms)
            train_lrhs_all.append(temp_lrhs)

    train_hrhs_all = np.array(train_hrhs_all, dtype='float16')
    train_hrms_all = np.array(train_hrms_all, dtype='float16')
    train_lrhs_all = np.array(train_lrhs_all, dtype='float16')

    index = [i for i in range(train_hrhs_all.shape[0])]
    random.seed(2022)
    random.shuffle(index)
    train_hrhs = train_hrhs_all[index, :, :, :]
    train_hrms = train_hrms_all[index, :, :, :]
    train_lrhs = train_lrhs_all[index, :, :, :]

    print(train_hrhs.shape, train_hrms.shape, train_lrhs.shape)

    """train net"""
    print('training...')

    def lr_schedule(epoch):
        lr = 5e-4
        if epoch > 40:
            lr *= 1e-2
        elif epoch > 20:
            lr *= 1e-1
        return lr

    model = pnn_net(lrhs_size=(int(training_size / ratio), int(training_size / ratio), C),
                    hrms_size=(training_size, training_size, c))
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, betas=(0.9, 0.999), eps=1e-7)

    if hrhs is None:
        num_val = int(train_hrhs.shape[0] * 0.33)
        fit_lrhs = train_lrhs[:-num_val]
        fit_hrms = train_hrms[:-num_val]
        fit_hrhs = train_hrhs[:-num_val]
        val_lrhs = train_lrhs[-num_val:]
        val_hrms = train_hrms[-num_val:]
        val_hrhs = train_hrhs[-num_val:]
    else:
        fit_lrhs = train_lrhs
        fit_hrms = train_hrms
        fit_hrhs = train_hrhs
        val_lrhs = valid_lrhs_all
        val_hrms = valid_hrms_all
        val_hrhs = valid_hrhs_all

    print('using device:', device)
    if device.type == 'cuda':
        print('gpu:', torch.cuda.get_device_name(0))

    best_psnr = -1e9
    best_path = sdir + 'PNN_model.pth'
    num_train = fit_hrhs.shape[0]

    for epoch_idx in range(epoch):

        lr = lr_schedule(epoch_idx)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        index = [i for i in range(num_train)]
        random.shuffle(index)

        total_loss = 0.0
        model.train()
        for b in tqdm(range(0, num_train, 32), desc='epoch %d' % epoch_idx, leave=False):

            batch_index = index[b:b + 32]
            lrhs_b = torch.from_numpy(fit_lrhs[batch_index]).permute(0, 3, 1, 2).float().to(device)
            hrms_b = torch.from_numpy(fit_hrms[batch_index]).permute(0, 3, 1, 2).float().to(device)
            hrhs_b = torch.from_numpy(fit_hrhs[batch_index]).permute(0, 3, 1, 2).float().to(device)

            fake = model(lrhs_b, hrms_b)
            loss = F.mse_loss(fake, hrhs_b)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_index)

        train_loss = total_loss / num_train
        val_p = evaluate_psnr(model, val_lrhs, val_hrms, val_hrhs)

        print('epoch: %d, lr: %g, train_loss: %f, val_psnr: %f' % (epoch_idx, lr, train_loss, val_p))

        if val_p > best_psnr:
            best_psnr = val_p
            torch.save(model.state_dict(), best_path)

    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))

    """eval"""
    print('evaling...')

    del train_hrhs, train_hrms, train_lrhs
    del train_hrhs_all, train_hrms_all, train_lrhs_all
    gc.collect()
    torch.cuda.empty_cache()

    used_lrhs = np.expand_dims(lrhs, 0)
    used_hrms = np.expand_dims(hrms, 0)

    new_M = min(M, m * ratio)
    new_N = min(N, n * ratio)

    print('output image size:', new_M, new_N)

    test_label = np.zeros((new_M, new_N, C), dtype='uint8')

    used_lrhs = np.float16(used_lrhs[:, :new_M // ratio, :new_N // ratio, :])
    used_hrms = np.float16(used_hrms[:, :new_M, :new_N, :])

    used_lrhs = np.pad(used_lrhs, ((0, 0), (left_pad // ratio, testing_size // ratio), (left_pad // ratio, testing_size // ratio), (0, 0)), mode='symmetric')
    used_hrms = np.pad(used_hrms, ((0, 0), (left_pad, testing_size), (left_pad, testing_size), (0, 0)), mode='symmetric')

    model.eval()
    with torch.no_grad():
        for h in tqdm(range(0, new_M, reconstructing_size)):

            eval_lrhs = []
            eval_hrms = []
            for w in range(0, new_N, reconstructing_size):

                temp_lrhs = used_lrhs[0, int(h / ratio):int((h + testing_size) / ratio),
                                       int(w / ratio):int((w + testing_size) / ratio), :]
                temp_hrms = used_hrms[0, h:h + testing_size, w:w + testing_size, :]

                eval_lrhs.append(temp_lrhs)
                eval_hrms.append(temp_hrms)

            eval_lrhs = np.array(eval_lrhs)
            eval_hrms = np.array(eval_hrms)

            all_fake = []
            for b in range(0, eval_lrhs.shape[0], 32):
                lrhs_b = torch.from_numpy(eval_lrhs[b:b + 32]).permute(0, 3, 1, 2).float().to(device)
                hrms_b = torch.from_numpy(eval_hrms[b:b + 32]).permute(0, 3, 1, 2).float().to(device)
                fake = model(lrhs_b, hrms_b)
                all_fake.append(fake.permute(0, 2, 3, 1).cpu().numpy())

            all_fake = np.concatenate(all_fake, axis=0)
            all_fake = np.clip(all_fake, 0, 1)
            all_fake = np.uint8(all_fake * 255)

            all_fake = all_fake[:, left_pad:(testing_size - left_pad), left_pad:(testing_size - left_pad), :]
            all_fake = np.transpose(all_fake, axes=[1, 0, 2, 3])
            all_fake = np.reshape(all_fake, (testing_size - 2 * left_pad, -1, C))

            all_fake = all_fake[:, :new_N, :]

            if h + testing_size > new_M:
                all_fake = all_fake[:new_M - h, :, :]

            test_label[h:h + reconstructing_size, :, :] = all_fake

    return np.uint8(test_label)


if __name__ == "__main__":
    pup = pnn_net()
