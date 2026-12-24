#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  9 18:06:20 2019

@author: -
"""

import os

from helper_functions_clstm import getStackAndMask
from helper_functions_clstm import normalize
from helper_functions_clstm import avgNeuronActStats
from helper_functions_clstm import readNeuronsData
from helper_functions_clstm import inpaintAndCompositeStack
from helper_functions_clstm import sum_stack

import matplotlib.pyplot as plt
from utils import IndexTracker
from utils import stack3d


data_folder = '/home/wabbas/NeuronsDetection/Data/Supervised/Training/'
neuronsFolders = [[os.path.join(data_folder,'neurofinder.01.00')],\
             [os.path.join(data_folder,'neurofinder.01.01')],\
             [os.path.join(data_folder,'neurofinder.02.00')],\
             [os.path.join(data_folder,'neurofinder.02.01')],\
             [os.path.join(data_folder,'neurofinder.04.00')],\
             [os.path.join(data_folder,'neurofinder.04.01')],\
             [os.path.join(data_folder,'neurofinder.00.00')]]
 

folderCount = 0

#stack,mask,regions = getStackAndMask(neuronsFolders[folderCount])
stackr,maskn,regions = getStackAndMask(neuronsFolders[folderCount],1000,'a')

n_sum = 10; nf = 1000
stack = sum_stack(stackr[:,:,0:nf],n_sum)
print(stack.shape)

stack = normalize(stack)

maskn[maskn>0]=1

stack3 = stack3d(stack,maskn,40)

fig, ax = plt.subplots(1, 1)
#tracker = IndexTracker(ax, stack[250:450,50:250,:])
tracker = IndexTracker(ax, stack)

fig.canvas.mpl_connect('scroll_event', tracker.onscroll)
plt.show()



'''
mask = np.load('mask_folder_'+str(folderCount)+'.npy')
regions = np.load('regions_folder_'+str(folderCount)+'.npy')

print('Data read')
avg_neuron_act,actMean,actStd = avgNeuronActStats(stack,regions)
print('Stats calculated')
x_seqf,y_seqf = readNeuronsData(stack,\
                                regions,networkConfig['seql'],0\
                                ,num_layers,r_scale)'''