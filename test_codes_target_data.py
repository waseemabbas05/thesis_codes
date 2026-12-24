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

from helperFunctions import getStackAndMask

neuronsFolders = [['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.00'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.01'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.02'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.03']]
 

stack,mask,regions = getStackAndMask(neuronsFolders[0])
'''
stackin=stack[:,:,0:50] #input stack

lr = len(regions)
fgmask = np.zeros([512,512]) # neuron mask float
fgmaskb = np.zeros([512,512]) # nuron mask binary
fgmaskb1 = np.zeros([512,512]) # nuron mask binary
bgmask = np.zeros([512,512]) # background mask
bomask = np.zeros([512,512]) # boundaries
pmask = np.zeros([512,512]) # boundaries
nn = np.zeros([330,1])
for i in range(lr): # neuron by neuron
    print(i)
    fgmaskb = np.zeros([512,512]) # nuron mask binary
    fgmaskb1 = np.zeros([512,512]) # nuron mask binary
    coords=regions[i]["coordinates"]
    cx = np.zeros([len(coords),1],dtype=int) #x-coordinate
    ry = np.zeros([len(coords),1],dtype=int) #y-coordinate
    for j in range(len(coords)):
        ct = coords[j]
        cx[j] = ct[0]
        ry[j] = ct[1]
    fgmaskb[ry,cx] = 1
    if np.max(stackm[stackm>0])<.5:
        fgmaskb[ry,cx] = 0
        fgmaskb1[ry,cx] = 0
    else:
        fgmask[ry,cx] = np.mean(stackm[stackm>0])
bgmask[fgmask==0]=1
#im2, contours, hierarchy = cv.findContours(fgmaskb, cv.RETR_TREE, cv.CHAIN_APPROX_NONE)
'''


