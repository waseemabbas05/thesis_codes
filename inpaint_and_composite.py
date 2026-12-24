#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Apr 19 17:05:33 2019

@author: -
"""
import numpy as np
from math import sqrt
from poissonBlending import blend

def deleteNeurons(maskO,regions,delp,dthresh):
    '''
    Inputs:
        maskO : original mask of neurons
    regions: list of neurons coordinates (read from json file)
    delp : %age of new neurons to be deleted
    dthresh : distance threshold for determining if neuron touch each other
    
    Outputs:
        maskn : new mask'''

    
    # extract center of mass and radius of neuron
    # center of mass is the middle coordinate and radius is the half distance between max
    # and min coordinates (either x or y)
    # 1st column contains radius, 2nd column contains x-coordinate of the centroid 
    # (column) and 3rd column contains y-coordinate (row)
    proRegs = np.zeros([len(regions),3])
    
    for i in range(len(regions)):
        ct = regions[i]
        coords = np.array(ct["coordinates"])
        proRegs[i,0] = 0.5*float(max([np.max(coords[:,0])-np.min(coords[:,0]),\
               np.max(coords[:,1])-np.min(coords[:,1])]))
        proRegs[i,1] = .5*float(np.max(coords[:,0])+np.min(coords[:,0]))
        proRegs[i,2] = .5*float(np.max(coords[:,1])+np.min(coords[:,1]))
        
    d = np.zeros([len(regions),len(regions)])
    for i in range(len(regions)):
        for j in range(len(regions)):
            d[i,j] = sqrt((proRegs[i,2]-proRegs[j,2])**2+\
            (proRegs[i,1]-proRegs[j,1])**2)
            if i==j:
                d[i,j]=1000
            
    count = 0
    delnum = int(np.round(delp[0]*len(regions)))
    maskdn = np.zeros(np.shape(maskO))
    maskrn = np.zeros(np.shape(maskO))
    countn = 0
    regionsn = list()
    ri = np.random.permutation(len(regions))
    for i in range(len(regions)):
        if np.min(d[:,ri[i]])>dthresh and count<delnum:
            count = count+1
            #r,c = np.where(maskO==i+1)
            ct = regions[ri[i]]
            coords = np.array(ct["coordinates"])
            r = coords[:,0]; c = coords[:,1]
            
            for j in range(len(r)):
                maskdn[r[j],c[j]]= count
        else:
            regionsn.append(regions[ri[i]])
            countn = countn+1
            #rn,cn = np.where(maskO==i+1)
            ct = regions[ri[i]]
            coords = np.array(ct["coordinates"])
            rn = coords[:,0]; cn = coords[:,1]
            for jn in range(len(rn)):
                maskrn[rn[jn],cn[jn]]= countn
            
    
    return maskdn,maskrn,regionsn
            

def addNeurons(maskO,img_src,regions,addp,dthresh):
    '''Inputs:
    maskO : original mask of neurons
    img_src : original image stack
    regions: list of neurons coordinates (read from json file)
    addp : %age of new neurons added
    dthresh : distance threshold for determining if neuron touch each other
    
    Outputs:
    maskn : new mask
    img_src_n : source stack for image compositing'''
    
    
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
    xc = 15+np.random.rand(len(regions))*(maskO.shape[1]-30)
    xc=np.round(xc)
    yr = 15+np.random.rand(len(regions))*(maskO.shape[0]-30)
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
    addnum = int(np.round(addp[0]*len(regions)))
    maskn = np.zeros(np.shape(maskO)) # new mask   
    img_src_n = np.zeros(np.shape(img_src)) # new source image
    img_src_n = img_src_n.astype(np.int64)
    regionsn=regions
    for i in range(len(regions)):
        if np.min(d[:,i])>dthresh:
            count = count+1
            if count>addnum:
                break
            ct = regions[i]
            ctn=ct
            coords = np.array(ct["coordinates"])
            r = coords[:,0]; c = coords[:,1]
            coordsn = coords
            dr = newLoc[i,0] - 0.5*(np.max(r)+np.min(r))
            dc = newLoc[i,1] - 0.5*(np.max(c)+np.min(c))
            nr = r+dr; nr = nr.astype(int)
            nc = c+dc; nc = nc.astype(int)
            coordsn[:,0] = nr
            coordsn[:,1] = nc
            ctn["coorinates"]=coordsn
            ctn["id"] = ct["id"]+1000
            regionsn.append(ctn)
            for j in range(len(r)):
                maskn[nr[j],nc[j]]= 255
                
                img_src_n[nr[j],nc[j],:] = img_src[r[j],c[j],:]
                # in new source image, copy neuron from original source image onto
                # the newly created location in all of slices
    return maskn,img_src_n,regionsn
    
def inpaintPDE(Img,mask,params):
    '''
    This function accepts an image, an inpainting mask as arguments and then inpaints
    the image acoording to the mask and parameters
    Inputs:
        Img: Source image (Rows by Cols)
        mask: Inpainting mask
        params: parameters for inpainting 
        
    Outputs:
        r_img: inpainted image
    '''
    rows,cols = np.where(mask>0)
    r_img = np.double(Img)
    alpha = params["alpha"]
    niter = params["niter"]
    step = params["step"]
    
    for i in range(niter):
        for j in range(len(rows)):
            y = rows[j]
            x = cols[j]
            sec_grad = r_img[y-1,x]+r_img[y+1,x]+r_img[y,x-1]+r_img[y,x+1]-4*r_img[y,x]
            r_img[y,x] = r_img[y,x]+alpha*sec_grad
        alpha = alpha*step
    
    return r_img
    

def inpaintAndCompositeStack(stack,mask,regions,params):
    '''
    This function inpints and composites a whole stack of images. It accepts a stack,
    regions of neurons (read from json file which contains coordinates of each neuron)
    and then apply custum designed inpainting and compositing procedure to the whole
    stack. The reuls is a new stack created from the old one with different pattern
    of neuronal activity
    Inputs: 
        stack: image stack of neuronal acitivity (calcium imaging data)
        mask: mask of neurons
        regions: list of coordinates for all neurons
        params: parameters for inpainting
        
    Outputs:
        stackn: newly created stack with different pattern of neuronal activity
    '''
    addp = params["addp"] # percentage of new neurons to add
    delp = params["delp"] # percentage of neurons to delete from original stack
    dthresh = params["dthresh"] # distace threshold between neurons
    
    maskdn,maskdrn,regionsdn = deleteNeurons(mask,regions,delp,dthresh)
    # deletion mask for neurons
    
    maskan,stack_src,regionsan = addNeurons(maskdrn,stack,regionsdn,addp,dthresh)
    # addition mask and new source stack for compisiting
    
    rows,cols,channels = stack.shape # shape of original stack
    stackn = np.zeros(stack.shape) # new stack
    tmp = np.zeros([rows,cols]) # temporary variable to hold processed slices
    
    for i in range(channels):
        tmps = stack_src[:,:,i] # extract a slice from source stack
        tmp = stack[:,:,i] # extract a slice from original stack
        tmp = inpaintPDE(tmp,maskdn,params) # inpaint original slice with deletion mask
        stackn[:,:,i] = blend(tmp, tmps, maskan, offset=(0, 0)) # compsite
    return stackn,regionsan