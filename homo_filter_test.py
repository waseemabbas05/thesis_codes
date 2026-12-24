#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Apr 13 02:07:02 2019

@author: -
"""
import cv2
import numpy as np
import os

import matplotlib.pyplot as plt
from utils import IndexTracker
from homo_filter import HomomorphicFilter
from homo_filter import apply_homo_3
from utils import stack3d
from helperFunctions_double_clstm import sum_stack

data_folder = '/home/wabbas/NeuronsDetection/Data/Supervised/Training/'
neuronsFolders = [[os.path.join(data_folder,'neurofinder.00.00')],\
             [os.path.join(data_folder,'neurofinder.01.01')],\
             [os.path.join(data_folder,'neurofinder.02.00')],\
             [os.path.join(data_folder,'neurofinder.02.01')],\
             [os.path.join(data_folder,'neurofinder.04.00')],\
             [os.path.join(data_folder,'neurofinder.04.01')]]
 

folderCount = 3

# Homomorphic filter class
from helperFunctions_double_clstm import getStackAndMask
stackr,maskn,regions = getStackAndMask(neuronsFolders[folderCount],2000)

# Code parameters

filter_params = [10,5]
a=.25;b=.84;
stackf = apply_homo_3(stackr,a,b,filter_params)

#####
n_sum = 25; nf = 2000
stacks = sum_stack(stackf[:,:,0:nf],n_sum)


fig, ax = plt.subplots(1, 1)
#tracker = IndexTracker(ax, stack[250:450,50:250,:])
tracker = IndexTracker(ax, stacks)

fig.canvas.mpl_connect('scroll_event', tracker.onscroll)
plt.show()
