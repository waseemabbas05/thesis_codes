#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  9 18:56:58 2019

@author: -
"""
import matplotlib.pyplot as plt
import numpy as np

def multi_slice_viewer(volume):
    fig, ax = plt.subplots()
    ax.volume = volume
    ax.index = volume.shape[2] 
    ax.imshow(volume[ax.index])
    fig.canvas.mpl_connect('key_press_event', process_key)

def process_key(event):
    fig = event.canvas.figure
    ax = fig.axes[0]
    if event.key == 'j':
        previous_slice(ax)
    elif event.key == 'k':
        next_slice(ax)
    fig.canvas.draw()

def previous_slice(ax):
    """Go to the previous slice."""
    volume = ax.volume
    ax.index = (ax.index - 1) % volume.shape[0]  # wrap around using %
    ax.images[0].set_array(volume[ax.index])

def next_slice(ax):
    """Go to the next slice."""
    volume = ax.volume
    ax.index = (ax.index + 1) % volume.shape[0]
    ax.images[0].set_array(volume[ax.index])
    
    
class IndexTracker(object):
    def __init__(self, ax, X):
        self.ax = ax
        ax.set_title('use scroll wheel to navigate images')

        self.X = X
        if len(X.shape)>3:
            rows, cols, chan,self.slices = X.shape
        else:
            rows, cols, self.slices = X.shape
            
        self.ind = self.slices//2
        print(self.ind)
        if len(X.shape)>3:
            self.im = ax.imshow(self.X[:, :,:, self.ind])
        else:
            self.im = ax.imshow(self.X[:, :, self.ind])
        self.update()

    def onscroll(self, event):
        print("%s %s" % (event.button, event.step))
        print(self.ind)
        if event.button == 'up':
            self.ind = (self.ind + 1) % self.slices
        else:
            self.ind = (self.ind - 1) % self.slices
        self.update()

    def update(self):
        if len(self.X.shape)>3:
            self.im.set_data(self.X[:, :, :,self.ind])
        else:
            self.im.set_data(self.X[:, :,self.ind])
        
        self.im.axes.figure.canvas.draw()

def stack3d(stack,mask,scale):
    mask = mask.astype(float)
    mask[mask>0] = np.max(stack)
    w,h,f = stack.shape
    stack3 = np.zeros([w,h,3,f])
    for i in range(f):
        stack3[:,:,0,i] = stack[:,:,i]
        stack3[:,:,2,i] = stack[:,:,i]
        stack3[:,:,1,i] = mask/scale
    return stack3

def myFun(*argv): 
    folder = argv[0]
    num_read = argv[1]
    print(num_read+50)
    print(folder)
    print(len(argv))
    for arg in argv: 
        print("Next argument through *argv :", arg)
        
def corr_image(stack,n):
    r,c,ch = stack.shape
    corr_img = np.zeros(stack.shape)
    for ni in range(ch):
        if (ni<n):
            in1 = 0; in2 = 2*n+ni
        elif ni>ch-n:
            in1 = ni-2*n; in2=ch
        else:
            in1 = ni-n; in2 =ni+n
            
        for ri in range(r):
            for ci in range(c):
                v = stack[ri,ci,in1:in2]
    

def hist_eq(image, number_bins=256):
    # from http://www.janeriksolem.net/2009/06/histogram-equalization-with-python-and.html

    # get image histogram
    image_histogram, bins = np.histogram(image.flatten(), number_bins, density=True)
    cdf = image_histogram.cumsum() # cumulative distribution function
    cdf = 255 * cdf / cdf[-1] # normalize

    # use linear interpolation of cdf to find new pixel values
    image_equalized = np.interp(image.flatten(), bins[:-1], cdf)

    return image_equalized.reshape(image.shape), cdf