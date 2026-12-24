#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  9 09:05:48 2019

@author: -
"""

import os
import mpldatacursor as mpdc
import numpy as np
from matplotlib import pyplot as plt
folder = '/home/wabbas/NeuronsDetection/Codes/Python/RNN-UNet/saved_clstm'
n = 3;
inputs = np.load(os.path.join(folder,'input_'+str(n)+'.npy'))
targets = np.load(os.path.join(folder,'target_'+str(n)+'.npy'))
pred = np.load(os.path.join(folder,'pred_'+str(n)+'.npy'))

class Formatter(object):
    def __init__(self, im):
        self.im = im
    def __call__(self, x, y):
        z = self.im.get_array()[int(y), int(x)]
        return 'x={:.01f}, y={:.01f}, z={:.01f}'.format(x, y, z)

data = targets[0,:,:]

fig, ax = plt.subplots()
ax.imshow(data, interpolation='none')

mpdc.datacursor(hover=True, bbox=dict(alpha=1, fc='w'))
plt.show()