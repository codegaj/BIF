# -*- coding: utf-8 -*-
"""
@author: gaj
"""
import numpy as np
import os
import scipy.io as sio
import time
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from Resample import resample
from ssim import ssim
e = 1e-8

# make the relative paths below (./data, ./ani_gaussian) independent of the launch directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data = sio.loadmat('./data/qbtrain.mat')
msi = data['mstrain'][:, :, :]/2048.0
pan = data['pantrain']/2048.0
pan = np.expand_dims(pan, -1)

stride = 64
ch_m = 4
ch_p = 1

msi = np.expand_dims(msi, 0)
pan = np.expand_dims(pan, 0)

# IK
#data = sio.loadmat('./data/iktrain.mat')
#msi = data['mstrain'][:, :, :]/2048.0
#pan = data['pantrain']/2048.0
#pan = np.expand_dims(pan, -1)
#
#stride = 64
#ch_m = 4
#ch_p = 1
#
#msi = np.expand_dims(msi, 0)
#pan = np.expand_dims(pan, 0)

# Wash / WV2 (8 bands)
#data = sio.loadmat('./data/washtrain.mat')
#msi = data['mstrain'][:, :, :]/2048.0
#pan = data['pantrain']/2048.0
#pan = np.expand_dims(pan, -1)
#
#stride = 64
#ch_m = 8
#ch_p = 1
#
#msi = np.expand_dims(msi, 0)
#pan = np.expand_dims(pan, 0)

# GF2
#msi = np.load('./data/GF2/msi.npy')
#msi = msi/np.max(msi)
#pan = np.load('./data/GF2/pan.npy')
#pan = pan/np.max(pan)
#
#stride = 128
#ch_m = 4
#ch_p = 1
#
#msi = np.expand_dims(msi, 0)
#pan = np.expand_dims(pan, 0)

scale = 4
st = 1

print(np.max(msi), np.max(pan))

new_M = min(int(pan.shape[1]/scale)*scale, int(msi.shape[1]*scale))
new_N = min(int(pan.shape[2]/scale)*scale, int(msi.shape[2]*scale))

pan = pan[:, :new_M, :new_N, :]
msi = msi[:, :int(new_M/scale), :int(new_N/scale), :]

print('pan shape: ', pan.shape, 'msi shape: ', msi.shape)

a = np.array([i for i in range(pan.shape[1])])
b = np.array([i for i in range(pan.shape[2])])
c = np.meshgrid(a, b, indexing='ij')

#[-1, 1]
c0 = np.expand_dims(-1+2*c[0]/(pan.shape[1]-1), -1)
c1 = np.expand_dims(-1+2*c[1]/(pan.shape[2]-1), -1)

ce = np.concatenate((c0, c1), -1)
ce = np.expand_dims(ce, 0)

train_msi_all = []
train_pan_all = []
train_coo_all = []

ls = 32
hs = scale*ls

#here register lrhs image
for ji, j in enumerate(tqdm(range(0, new_M-hs+1, stride))):
    if j+hs>new_M:
        start_j = new_M-hs
    else:
        start_j = j
    for ki, k in enumerate(range(0, new_N-hs+1, stride)):
        if k+hs>new_N:
            start_k = new_N-hs
        else:
            start_k = k

        temp_pan = pan[0, start_j:start_j+hs, start_k:start_k+hs, :]

        if np.max(temp_pan)!=0:

            temp_msi = msi[0, int(start_j/scale):int(start_j/scale)+ls, int(start_k/scale):int(start_k/scale)+ls, :]
            temp_coo = ce[0, start_j:start_j+hs, start_k:start_k+hs, :]

            train_msi_all.append(temp_msi)
            train_pan_all.append(temp_pan)
            train_coo_all.append(temp_coo)

train_msi_all = np.array(train_msi_all, dtype='float16')
train_pan_all = np.array(train_pan_all, dtype='float16')
train_coo_all = np.array(train_coo_all, dtype='float16')
train_coo_all = np.reshape(train_coo_all, (-1, hs*hs, 2))
###############################################################################
a = np.random.random((ch_m, ch_p))
a = a/np.sum(a, axis=0)
spek = nn.Parameter(torch.tensor(a, dtype=torch.float32, device=device))

spek1 = spek
###############################################################################
sigma_matrix = nn.Parameter(torch.eye(2, dtype=torch.float32, device=device))
mask = torch.tensor([[1.0, 0], [1.0, 1.0]], dtype=torch.float32, device=device)

grid = torch.meshgrid(
        torch.arange(15, device=device), torch.arange(15, device=device), indexing='ij'
    )

grid = torch.stack(grid, axis=-1)
grid = grid.to(dtype=torch.float32)
grid = grid - 7

grid  = grid.unsqueeze(-1)
gridt = grid.permute(0, 1, 3, 2)
###############################################################################

def locnet1():

    generator_model = nn.Sequential(
        nn.Linear(2, 200),
        nn.ReLU(),

        nn.Linear(200, 50),
        nn.ReLU(),

        nn.Linear(50, 2)
    )

    return generator_model

locnet1 = locnet1().to(device)
###############################################################################
def forward(imsi, ipan, icoo):

    incoo1 = icoo.reshape(-1, 2)

    offset1 = locnet1(incoo1)
    offset1 = offset1.reshape(-1, hs, hs, 2)

    o_pan = resample()([offset1, ipan])

    ms = sigma_matrix*mask
    INV = torch.matmul(ms.transpose(0, 1), ms)

    t = torch.matmul(gridt, INV)
    t = torch.matmul(t, grid)

    spak = torch.exp(-0.5*t.squeeze())

    spak = spak/torch.sum(spak)

    spak1 = spak.unsqueeze(-1)
    spak1 = spak1.unsqueeze(-1)
    spak1 = spak1.repeat(1, 1, ch_p, 1)

    pre_pan = F.conv2d(o_pan, spak1.permute(2, 3, 0, 1), stride=1, padding=7, groups=ch_p)

    pre_pan = pre_pan[:, :, st::scale, st::scale]
    pre_pan = pre_pan[:, :, 5:-5, 5:-5]

    pre_msi = F.conv2d(imsi, spek1.t().reshape(ch_p, ch_m, 1, 1))
    pre_msi = pre_msi[:, :, 5:-5, 5:-5]
    loss = 1-ssim(pre_msi, pre_pan, max_val=1.0)

    return loss, spak, spek1, offset1, o_pan, pre_pan, pre_msi
###############################################################################
optimizer = torch.optim.Adam(list(locnet1.parameters()) + [spek, sigma_matrix],
                             lr=0.001, betas=(0.9, 0.999), eps=1e-7)

def f1(inputs):

    msi_batch, pan_batch, coo_batch = inputs

    imsi = torch.from_numpy(msi_batch).permute(0, 3, 1, 2).float().to(device)
    ipan = torch.from_numpy(pan_batch).permute(0, 3, 1, 2).float().to(device)
    icoo = torch.from_numpy(coo_batch).float().to(device)

    loss, spak, spek1, offset1, o_pan, pre_pan, pre_msi = forward(imsi, ipan, icoo)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return (loss.item(), spak.detach().cpu().numpy(), spek1.detach().cpu().numpy(),
            offset1.detach().cpu().numpy(), sigma_matrix.detach().cpu().numpy())

# f1 and f2 are identical in the original code
f2 = f1

def f3(inputs):

    msi_batch, pan_batch, coo_batch = inputs

    imsi = torch.from_numpy(msi_batch).permute(0, 3, 1, 2).float().to(device)
    ipan = torch.from_numpy(pan_batch).permute(0, 3, 1, 2).float().to(device)
    icoo = torch.from_numpy(coo_batch).float().to(device)

    with torch.no_grad():
        loss, spak, spek1, offset1, o_pan, pre_pan, pre_msi = forward(imsi, ipan, icoo)

    return (spek1.detach().cpu().numpy(), spak.detach().cpu().numpy(),
            o_pan[:, :, 20:-20, 20:-20].permute(0, 2, 3, 1).detach().cpu().numpy(),
            offset1[:, 20:-20, 20:-20, :].detach().cpu().numpy(),
            pre_pan.permute(0, 2, 3, 1).detach().cpu().numpy(),
            pre_msi.permute(0, 2, 3, 1).detach().cpu().numpy())
###############################################################################

bs = 128
epoch=40
ks = []
epoch_loss=[]
epoch_n = []
epoch_time = []
start_time = time.time()
for i in range(epoch):
    tl = []
    index = [i for i in range(train_msi_all.shape[0])]
    random.shuffle(index)
    for j in range(train_pan_all.shape[0]//bs):

        if i<1:
            l, spak, spek_out, offset1, sigma_out = f1([train_msi_all[index[j*bs:(j+1)*bs], ...], train_pan_all[index[j*bs:(j+1)*bs], ...], train_coo_all[index[j*bs:(j+1)*bs], ...]])
        else:
            l, spak, spek_out, offset1, sigma_out = f2([train_msi_all[index[j*bs:(j+1)*bs], ...], train_pan_all[index[j*bs:(j+1)*bs], ...], train_coo_all[index[j*bs:(j+1)*bs], ...]])

        if j%10==0:
            print('loss: ', l, 'sigma_matrix: ', sigma_out)

        tl.append(l)

        if i==0 and j==0:
            epoch_loss.append(l)
            epoch_n.append(i)

    ks.append(spak)

    end_time = time.time()

    temp_loss = sum(tl)/(train_pan_all.shape[0]//bs)

    print('epoch: %d, train_loss: %f'%(i, temp_loss))

    epoch_loss.append(temp_loss)
    epoch_n.append(i+1)
    epoch_time.append(end_time-start_time)

    if i == epoch-1:
        R, C, _, __, ___, ____ = f3([train_msi_all[(j-2)*bs:(j-1)*bs, ...], train_pan_all[(j-2)*bs:(j-1)*bs, ...], train_coo_all[index[(j-2)*bs:(j-1)*bs], ...]])

        del train_pan_all
        del train_msi_all

        rec_size = (ls-10)*scale

        rec_hs = new_M-10*scale
        rec_ws = new_N-10*scale

        rec_pan = np.zeros((1, rec_hs, rec_ws, ch_p), dtype='float16')
        rec_off = np.zeros((1, rec_hs, rec_ws, 2), dtype='float16')

#        here register lrhs image
        for ji, j in enumerate(tqdm(range(0, new_M-hs+1+rec_size, rec_size))):

            if j+hs>new_M:
                start_j = new_M-hs
            else:
                start_j = j

            for ki, k in enumerate(range(0, new_N-hs+1+rec_size, rec_size)):

                if k+hs>new_N:
                    start_k = new_N-hs
                else:
                    start_k = k

                temp_hrms = pan[:, start_j:start_j+hs, start_k:start_k+hs, :]
                temp_lrhs = msi[:, int(start_j/scale):int(start_j/scale)+ls, int(start_k/scale):int(start_k/scale)+ls, :]

                if np.sum(temp_hrms)+np.sum(temp_lrhs)>0:

                    temp_coor = ce[:, start_j:start_j+hs, start_k:start_k+hs, :]
                    temp_coor = np.reshape(temp_coor, (1, hs*hs, 2))

                    _, __, temp, temp_off, temp_use_hrms, temp_use_lrhs = f3([temp_lrhs, temp_hrms, temp_coor])

                    rec_pan[:, start_j:start_j+rec_size, start_k:start_k+rec_size, :] = np.float16(temp)
                    rec_off[:, start_j:start_j+rec_size, start_k:start_k+rec_size, :] = np.float16(temp_off)

        os.makedirs('./ani_gaussian/reg_p', exist_ok=True)
        np.save('./ani_gaussian/reg_p/C', C)
        np.save('./ani_gaussian/reg_p/R', R)

        plt.imsave('./ani_gaussian/reg_p/epoch_%d_x_shift.png'%(i), np.clip((rec_off[0, :, :, 0]), -5, 5), cmap='jet')
        plt.imsave('./ani_gaussian/reg_p/epoch_%d_y_shift.png'%(i), np.clip((rec_off[0, :, :, 1]), -5, 5), cmap='jet')

        np.save('./ani_gaussian/reg_p/reg_pan', rec_pan[0, :, :, :])
        np.save('./ani_gaussian/reg_p/rec_off', rec_off[0, :, :, :])
        np.save('./ani_gaussian/reg_p/ori_msi', msi[0, 5:-5, 5:-5, :])
        np.save('./ani_gaussian/reg_p/ori_pan', pan[0, 20:-20, 20:-20, :])

