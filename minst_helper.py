#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 14 18:16:32 2019

@author: -
"""

import numpy as np
from scipy.signal import decimate 
def create_mask_small(img):
    r,c = img.shape
    mask = np.zeros([r,c])
    mask[img>0]=1
    return mask

def sub_sample(n_act,sub_factor):
    r,c = n_act.shape
    n_r = round(r/sub_factor)
    ns_act = np.zeros([n_r,c])
    for i in range(c):
        ns_act[:,i] = decimate(n_act[:,i],sub_factor)
        
    return ns_act

def create_neuro_mnist_stack(mnist_data,neuron_act,stack_len):
    mnist_stack = np.zeros([280,280,stack_len])
    mnist_mask = np.zeros([280,280])
    for nr in range(10):
        for nc in range(10):
            inr1 = nr*28; inr2 = inr1+28;
            inc1 = nr*28; inc2 = inc1+28;
            
            seq1 = round(np.random.rand()*(neuron_act.shape[1]-stack_len-1))
            seq2 = seq1 + stack_len
            
            n_img = round(np.random.rand()*len(mnist_data))
            n_neuron = round(np.random.rand()*(neuron_act.shape[1]-1))
            mnist_img = np.asarray(mnist_data[n_img])
            mnist_img = np.reshape(mnist_img,[28,28])
            
            mask_small = create_mask_small(mnist_img)
            mnist_mask[inr1:inr2,inc1,inc2] = mask_small
            
            single_neuron_act = neuron_act[seq1:seq2,n_neuron]
            for ni in range(stack_len):
                rand_img = .66*np.ones([28,28])+np.random.rand(28,28)/3
                n_imgr = mnist_img*rand_img*single_neuron_act[ni]
                
                mnist_stack[inr1:inr2,inc1,inc2,ni] = n_imgr
                
    return mnist_stack,mnist_mask

            
    
        
        
    
    

