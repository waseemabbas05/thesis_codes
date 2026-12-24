#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Fri Sep  6 17:23:38 2019

@author: waseemabbas05
"""
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
from helpers_clstm_end2end import getStackAndMask
from helpers_clstm_end2end import augment_data
from helpers_clstm_end2end import overlap_mask


regions_folder = ['/home/waseemabbas05/Desktop/Studies/Active research/Neurons Detection/Codes/RNN-UNet'] ## folder containing ground truth json file
 
from homo_filter import apply_homo_3
filter_params = [9,5]


## Data folders
neuronsFolders = ['/home/waseemabbas05/Desktop/Studies/Data/Neurofinder/neurofinder.01.00'] # path to neurofinder folder
print('Reading data')
reg_path=''.join(map(str, regions_folder[0]))
#stack = getStackAndMask(neuronsFolders[0],-1,5,filter_params)

regions_folder= '/home/waseemabbas05/Desktop/Studies/Active research/Neurons Detection/Codes/RNN-UNet'
regions_file = os.path.join(regions_folder,'coords.json')
#st_file = os.path.join(regions_folder,'spike_times.npy') ## manually tracked spike times for each neuron. This will be removed
# in future versions completely
#mm_file = os.path.join(regions_folder,'Manual_Masks.npy') ## manual masks active at each temporal window (currently manual
# masks are computed for each 80 frames window)
#spike_times = np.load(st_file)
#manual_masks = np.load(mm_file)

print('Reading data')
reg_path=''.join(map(str, regions_folder[0]))
stack = getStackAndMask(neuronsFolders[0],-1,5,2,filter_params)
#stack = np.random.rand(512,512,748)

regions_folder= '/home/wabbas/Upload/upload_100/manual'
regions_file = os.path.join(regions_folder,'coords.json')

import json
with open(regions_file) as json_file:  
    regions = json.load(json_file)
    
x,y = augment_data(stack,regions)