#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 17 14:33:02 2019

@author: -
"""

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
from helperFunctions import inpaintAndCompositeStack

neuronsFolders = [['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.00'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.01'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.02'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.03']]
 

#stack,mask,regions = getStackAndMask(neuronsFolders[0])

params = {}
params["alpha"] = 0.2
params["beta"] = 0.5
params["niter"] = 50
params["step"] = 0.95
params["addp"] = 0.3;
params["delp"] = 0.2;
params["dthresh"] = 15;

stackn,regionsan = inpaintAndCompositeStack(stack[:,:,0:50],mask,regions,params)