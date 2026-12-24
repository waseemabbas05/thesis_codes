#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan  7 09:29:36 2019

@author: -
"""
from skimage import io
import os
import numpy as np
import matplotlib.pyplot as plt
import time
import tkinter as tk
from tkinter import filedialog as fd

import json
from scipy.misc import imread
from glob import glob
from math import sqrt
import fnmatch
import cv2 as cv
from scipy import stats

from helperFunctions import getStackAndMask
from helperFunctions import avgNeuronActStats
from helperFunctions import getProbMask
neuronsFolders = [['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.00'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.01'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.02'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.03']]
 

#stack,mask,regions = getStackAndMask(neuronsFolders[0])

#avg_neuron_act,actMean,actStd=avgNeuronActStats(stack,regions)
dt=10
for k in range(10):
    in1 = k*dt;in2 = in1+dt
    stack_small = stack[:,:,in1:in2]
    t_mask = getProbMask(stack,stack_small,regions,actMean,actStd)
    #plt.figure()
    plt.imshow(t_mask[:,:,0])
    plt.show()
    time.sleep(1)