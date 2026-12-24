#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr 19 17:01:02 2019

@author: -
"""
import numpy as np
import cv2
from scipy import stats

def getProbMask(stack,stack_small,regions,actMean,actStd):
    '''
    This functions create a probability mask for a smaller section of the stack. It
    estimates the probability of a region containing an active neuron over all the frames
    in smaller stack by comparing the cumulative density function of mean neuronal
    activity of that region to global neuronal activity over whole stack
    
    Inputs:
        stack: Complete neuron activity stack
        stack_small: small subset of the bigger stack
        regions: list of coordinates for all the neurons
        actMean: mean activity values for all the neurons
        actStd: std of neuronal activity
        
    Outputs:
        target_mask: 3 layerd mask with same width and height as original stack
        1st layer have probabilities for all pixels if they belong to an active neuron
        region. 2nd layer are neurons region boundaries. 3rd layers is a binary mask
        for pixels if they belong to background.
    '''
    rows,cols,layers = stack_small.shape # dimensions of small stack
    target_mask = np.zeros([rows,cols,3]) # 3 layered target mask
    target_mask[:,:,2]= np.ones([rows,cols]) # Initialize background mask as all ones
    b_mask = np.zeros([rows,cols]) # boundary mask
    n_mask = np.zeros([rows,cols]) # neurons mask
    bg_mask = np.ones([rows,cols]) # background mask
    
    for i in range(len(regions)-250):
        b_maskt = np.zeros([rows,cols]) # boundary mask for a single neuron
        coords = regions[i]["coordinates"] # extract coordinates for neuron i
        x = np.array(coords)[:,0]
        y = np.array(coords)[:,1]
        stackn = stack_small[x,y,:] # extract data from all slices for neuron i
        stacknm = np.mean(stackn,0) # average over all coordinates
        stackcdf = stats.norm.cdf(stacknm,loc=actMean[i],scale=actStd[i])
        # calculate CDF using mean and std from the bigger stack
        if np.max(stackcdf)>0.1: # if max CDF is greater than 0.5, neuron present
            b_maskt[x,y] = 1 # neuron i mask
            b_mask = contoursMask(b_maskt,b_mask) # boundaries for neuron i
            n_mask[x,y] = np.max(stackcdf) #assign max CDF to neuron mask
            xit,yit = np.where(np.logical_and(n_mask>0,b_mask>0))
            b_mask[xit,yit] = 1 - np.max(stackcdf)
            bg_mask[x,y]=1 - np.max(stackcdf) 
            bg_mask[n_mask>0] = 0 
            
             
    target_mask[:,:,0] = n_mask
    target_mask[:,:,1] = b_mask
    target_mask[:,:,2] = bg_mask
    return target_mask

def getProbMask_nb(stack_small,regions,actMean,actStd):
    rows,cols,layers = stack_small.shape # dimensions of small stack
    target_mask = np.zeros([rows,cols,2]) # 3 layered target mask
    target_mask[:,:,1]= np.ones([rows,cols]) # Initialize background mask as all ones
    n_mask = np.zeros([rows,cols]) # neurons mask
    bg_mask = np.ones([rows,cols]) # background mask
    
    for i in range(len(regions)):
        coords = regions[i]["coordinates"] # extract coordinates for neuron i
        x = np.array(coords)[:,0]
        y = np.array(coords)[:,1]
        stackn = stack_small[x,y,:] # extract data from all slices for neuron i
        stacknm = np.mean(stackn,0) # average over all coordinates
        stackcdf = stats.norm.cdf(stacknm,loc=actMean[i],scale=actStd[i])
        # calculate CDF using mean and std from the bigger stack
        if np.max(stackcdf)>0.5: # if max CDF is greater than 0.5, neuron present
            n_mask[x,y] = np.max(stackcdf) #assign max CDF to neuron mask
            bg_mask[x,y]=1 - np.max(stackcdf) 
            
             
    target_mask[:,:,0] = n_mask
    target_mask[:,:,1] = bg_mask
    return target_mask

def getProbMask_simple(stack_small,regions,act_max,act_min):
    
    rows,cols,layers = stack_small.shape # dimensions of small stack
    target_mask = np.zeros([rows,cols,2]) # 3 layered target mask
    target_mask[:,:,1]= np.ones([rows,cols]) # Initialize background mask as all ones
    n_mask = np.zeros([rows,cols]) # neurons mask
    bg_mask = np.ones([rows,cols]) # background mask
    for i in range(len(regions)):
        coords = regions[i]["coordinates"] # extract coordinates for neuron i
        x = np.array(coords)[:,0]
        y = np.array(coords)[:,1]
        stackn = stack_small[x,y,:] # extract data from all slices for neuron i
        if np.max(np.mean(stackn,0))>act_min[i]:
            stacknm = (np.mean(stackn,0))/(act_max[i]-act_min[i]) # average over all coordinates
        else:
            stacknm = np.mean(stackn,0)/act_max[i]
        #if np.max(stacknm) >0.8: # if max CDF is greater than 0.5, neuron present
        n_mask[x,y] = np.max(stacknm) #assign max CDF to neuron mask
        bg_mask[x,y]=1 - np.max(stacknm)
            
             
    target_mask[:,:,0] = n_mask
    target_mask[:,:,1] = bg_mask
    return target_mask

def getProbMask_act(stack_small,regions,acts):
    
    rows,cols,layers = stack_small.shape # dimensions of small stack
    target_mask = np.zeros([rows,cols,2]) # 3 layered target mask
    target_mask[:,:,1]= np.ones([rows,cols]) # Initialize background mask as all ones
    n_mask = np.zeros([rows,cols]) # neurons mask
    bg_mask = np.ones([rows,cols]) # background mask
    for i in range(len(regions)):
        coords = regions[i]["coordinates"] # extract coordinates for neuron i
        x = np.array(coords)[:,0]
        y = np.array(coords)[:,1]
        ab = [np.mean(stack_small[x,y,:]),np.max(n_mask[x,y])]
        n_mask[x,y] = acts[i] #assign max CDF to neuron mask
        n_mask[x,y] = np.max(ab) #assign max CDF to neuron mask
        bg_mask[x,y]=1 - np.max(ab)
            
             
    target_mask[:,:,0] = n_mask
    target_mask[:,:,1] = bg_mask
    return target_mask
    
def contoursMask(b_maskt,b_mask):
    b_maskt = b_maskt.astype(np.uint8)
    kernel = np.ones((3,3),np.uint8)   
    im2, contours, hierarchy = cv2.findContours(b_maskt,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    contours = np.array(contours[0])
    rowsc = contours.shape[0]
    contours = np.reshape(contours,[rowsc,2])
    b_mask[contours[:,1],contours[:,0]]=1
    b_mask = cv2.dilate(b_mask,kernel,iterations = 1)
    return b_mask