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




'''Inputs:
maskO : original mask of neurons
img_src : original image stack
regions: list of neurons coordinates (read from json file)
addp : %age of new neurons added
dthresh : distance threshold for determining if neuron touch each other

Outputs:
maskn : new mask
img_src_n : source stack for image compositing'''

'''
addp=.3
dthresh=15
proRegs = np.zeros([len(regions),3])
# extract center of mass and radius of neuron
# center of mass is the middle coordinate and radius is the half distance between max
# and min coordinates (either x or y)
# 1st column contains radius, 2nd column contains x-coordinate of the centroid 
# (column) and 3rd column contains y-coordinate (row)
for i in range(len(regions)):
    ct = regions[i]
    coords = np.array(ct["coordinates"])
    proRegs[i,0] = 0.5*float(max([np.max(coords[:,0])-np.min(coords[:,0]),\
           np.max(coords[:,1])-np.min(coords[:,1])]))
    proRegs[i,1] = .5*float(np.max(coords[:,0])+np.min(coords[:,0]))
    proRegs[i,2] = .5*float(np.max(coords[:,1])+np.min(coords[:,1]))

# create neurons with random centroids. 1st column contains x-ccordinate (column)
# and 2nd column contains y-coordinate (row) of a centroid
xc = 15+np.random.rand(len(regions))*(maskO.shape[1]-31)
xc=np.round(xc)
yr = 15+np.random.rand(len(regions))*(maskO.shape[0]-31)
yr=np.round(yr)
newLoc = np.zeros([len(regions),2])
newLoc[:,0] = xc
newLoc[:,1] = yr
# find distance of all newly created centroids from original centroids of neurons
d = np.zeros([len(regions),len(regions)])
for i in range(len(regions)):
    for j in range(np.shape(newLoc)[0]):
        d[i,j] = sqrt((proRegs[i,2]-newLoc[j,1])**2+\
        (proRegs[i,1]-newLoc[j,0])**2)
        if i==j:
            d[i,j]=1000
        
# find out one by one if newly created centroid does not touch any original neuron
count = 0
addnum = round(addp*len(regions))
maskn = np.zeros(np.shape(maskO)) # new mask   
img_src_n = np.zeros(np.shape(img_src)) # new source image
for i in range(len(regions)):
    if np.min(d[:,i])>dthresh:
        count = count+1
        if count>addnum:
            break
        r,c = np.where(maskO==i+1)
        dr = newLoc[i,0] - 0.5*(np.max(r)+np.min(r))
        dc = newLoc[i,1] - 0.5*(np.max(c)+np.min(c))
        nr = r+dr; nr = nr.astype(int)
        nc = c+dc; nc = nc.astype(int)
        
        print('max r: '+str(np.max(r)))
        print('new r loc: '+str(0.5*(np.max(r)+np.min(r))))
        print('dr: '+str(dr))
        
        print('max c: '+str(np.max(c)))
        print('new c loc: '+str(0.5*(np.max(c)+np.min(c))))
        print('dc: '+str(dc))
        
        print('r: '+str(np.unique(r)))
        print('nr: ' + str(np.unique(nr)))
        print('c: '+str(np.unique(c)))
        print('nc: ' + str(np.unique(nc)))
        print('fuck u')
        '''
        print(np.max(r))
        print(np.max(c))
        print(np.max(newLoc[:,0]))
        print(np.max(newLoc[:,1]))'''
        for j in range(len(r)):
            maskn[nr[j],nc[j]]= 255
            
            img_src_n[nr[j],nc[j],:] = img_src[r[j],c[j],:]
            # in new source image, copy neuron from original source image onto
            # the newly created location in all of slices
            '''



