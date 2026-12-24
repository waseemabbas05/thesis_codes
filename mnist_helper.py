#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 14 18:16:32 2019

@author: -
"""

import numpy as np
from scipy.signal import decimate 
import cv2
import math
import os
def create_mask_small(img,num_l):
    r,c = img.shape
    if num_l==1:
        maskf = np.zeros([r,c])
        maskf[img>0]=1
        mask = maskf
    else:
        maskf = np.zeros([r,c])
        mask = np.zeros([r,c,num_l])
        maskb = np.ones([r,c])
        maskf[img>0]=1
        maskb[img>0]=0
        mask[:,:,0] = maskf
        mask[:,:,1] = maskb
    
    return mask

def create_summary_stack(stack,sum_l):
    stack = stack.astype(float)
    r,c,total_frames = stack.shape
    num_frames = int(np.floor(total_frames/sum_l))
    sum_stack = np.zeros([r,c,num_frames])
    for i in range(num_frames):
        in1 = i*sum_l; in2 = in1+sum_l
        sum_stack[:,:,i] = np.mean(stack[:,:,in1:in2],axis=2)
        if i%10==0:
            perc = 100*i/num_frames
            print(str(perc)+"% stack summarized")
    
    return sum_stack

def sub_sample(n_act,sub_factor):
    r,c = n_act.shape
    n_r = round(r/sub_factor)
    ns_act = np.zeros([n_r,c])
    for i in range(c):
        ns_act[:,i] = decimate(n_act[:,i],sub_factor)
        
    return ns_act

def rotate_modify(img,mask,num_l):
    w,h,c = mask.shape
    imgc = np.zeros([w,h,3])
    imgc[:,:,0] = img; imgc[:,:,1] = img; imgc[:,:,2] = img;
    maskc = np.zeros([w,h,3])
    angle = 9+np.random.rand()*350
    center = (w/2,h/2)
    M = cv2.getRotationMatrix2D(center, angle, 1)
    imgr = cv2.warpAffine(imgc, M, (w, h))
    imgn = np.mean(imgr,axis=2)
    if num_l==1:
        maskc[:,:,0] = mask; maskc[:,:,1] = mask; maskc[:,:,2] = mask;
        maskr = cv2.warpAffine(maskc, M, (w, h))
        maskr[maskr>0]=1
        maskn = np.max(maskr,axis=2)
    else:
        maskn = np.zeros([w,h,c])
        for i in range(c):
            maskc[:,:,0] = mask[:,:,i]; maskc[:,:,1] = mask[:,:,i]; maskc[:,:,2] = mask[:,:,i];
            maskr = cv2.warpAffine(maskc, M, (w, h))
            maskr[maskr>0]=1
            maskn[:,:,i] = np.max(maskr,axis=2)
            
    return imgn, maskn
    
def rand_del():
    if np.random.rand()<0.5:
        del_r = - round(14*np.random.rand())
    else:
        del_r =  round(14*np.random.rand())
        
    if np.random.rand()<0.5:
        del_c = - round(14*np.random.rand())
    else:
        del_c =  round(14*np.random.rand())
        
    return del_r,del_c
    

def create_neuro_mnist_stack(mnist_data,neuron_act,stack_len,num_mnist,num_l):
    N = 28*(2*num_mnist+1)
    bN = bin(N)
    Nn = int(math.pow(2,len(bN)-4))
    mnist_stackt = np.zeros([stack_len,N,N])
    mnist_stack = np.zeros([stack_len,Nn,Nn])
    
    '''mnist_maskt = np.zeros([N,N,2])
    mnist_mask = np.zeros([Nn,Nn,2])'''
    if num_l==1:
        mnist_maskt = np.zeros([N,N])
        mnist_mask = np.zeros([Nn,Nn])
    else:
        mnist_maskt = np.zeros([N,N,num_l])
        mnist_maskt[:,:,1] = np.ones([N,N])
        mnist_mask = np.zeros([Nn,Nn,num_l])
        mnist_mask[:,:,1] = np.ones([Nn,Nn])
        
    
    for nr in range(num_mnist):
        for nc in range(num_mnist):
            del_r,del_c = rand_del()
            inr1 = 2*nr*28+28; inr1 = inr1 + del_r; inr2 = inr1+28;
            inc1 = 2*nc*28+28; inc1 = inc1 + del_c; inc2 = inc1+28;
            
            seq1 = round(np.random.rand()*(neuron_act.shape[0]-stack_len-1))
            seq2 = seq1 + stack_len
            
            n_img = round(np.random.rand()*(len(mnist_data)-1))
            n_neuron = round(np.random.rand()*(neuron_act.shape[1]-1))
            mnist_img = np.asarray(mnist_data[n_img])
            mnist_img = np.reshape(mnist_img,[28,28])
            
            #kernel = np.ones((3,3), np.uint8)
            #img_r = scipy.ndimage.morphology.binary_dilation(mnist_img, structure=kernel, iterations=1)
            #img_r = scipy.ndimage.morphology.binary_erosion(img_r, structure=kernel, iterations=1)
            
            mask_small = create_mask_small(mnist_img,num_l)
            
            mnist_img,mask_small = rotate_modify(mnist_img,mask_small,num_l)
            #mnist_maskt[inr1:inr2,inc1:inc2,:] = mask_small
            if num_l==1:
                mask_small[mask_small>0]=1
                mnist_maskt[inr1:inr2,inc1:inc2] = mask_small
            else:
                m0 = mask_small[:,:,0]; m0[m0>0]=1; mask_small[:,:,0] = m0 
                mask_small[:,:,1]; 1-mask_small[:,:,0]
                mnist_maskt[inr1:inr2,inc1:inc2,:] = mask_small
                
            
            single_neuron_act = neuron_act[seq1:seq2,n_neuron]
            for ni in range(stack_len):
                rand_img = .66*np.ones([28,28])+np.random.rand(28,28)
                n_imgr = mnist_img*.0001+mnist_img*rand_img*single_neuron_act[ni]
                n_imgr = n_imgr/np.max(n_imgr)
                
                mnist_stackt[ni,inr1:inr2,inc1:inc2] = n_imgr
                
    
    '''mnist_mask[:,:,0] = cv2.resize(mnist_maskt[:,:,0],(int(Nn),int(Nn)))
    mnist_mask[:,:,1] = cv2.resize(mnist_maskt[:,:,1],(int(Nn),int(Nn)))
    mnist_mask[:,:,0] = cv2.resize(mnist_maskt[:,:,0],(int(Nn),int(Nn)))'''
    if num_l==1:
        mnist_mask = cv2.resize(mnist_maskt,(int(Nn),int(Nn)))
        
    else:
        mnist_maskt[:,:,1] = 1-mnist_maskt[:,:,0]
        mnist_mask[:,:,1] = cv2.resize(mnist_maskt[:,:,1],(int(Nn),int(Nn)))
        mnist_mask[:,:,0] = cv2.resize(mnist_maskt[:,:,0],(int(Nn),int(Nn)))
        
        
    for i in range(stack_len):
        mnist_stack[i,:,:] = 3*np.random.rand(Nn,Nn)+\
        cv2.resize(mnist_stackt[i,:,:],(int(Nn),int(Nn)))
        mnist_stack[i,:,:] = mnist_stack[i,:,:]/np.max(mnist_stack[i,:,:])
    return mnist_stack,mnist_mask

            


    
        
def make_video(images, outimg=None, fps=5, size=None,
               is_color=True, format="XVID"):
    """
    Create a video from a list of images.
 
    @param      outvid      output video
    @param      images      list of images to use in the video
    @param      fps         frame per second
    @param      size        size of each frame
    @param      is_color    color
    @param      format      see http://www.fourcc.org/codecs.php
    @return                 see http://opencv-python-tutroals.readthedocs.org/en/latest/py_tutorials/py_gui/py_video_display/py_video_display.html
 
    The function relies on http://opencv-python-tutroals.readthedocs.org/en/latest/.
    By default, the video will have the size of the first image.
    It will resize every image to this size before adding them to the video.
    """
    from cv2 import VideoWriter, VideoWriter_fourcc, imread, resize
    fourcc = VideoWriter_fourcc(*format)
    vid = None
    for image in images:
        if not os.path.exists(image):
            raise FileNotFoundError(image)
        img = imread(image)
        if vid is None:
            if size is None:
                size = img.shape[1], img.shape[0]
            vid = VideoWriter(outvid, fourcc, float(fps), size, is_color)
        if size[0] != img.shape[1] and size[1] != img.shape[0]:
            img = resize(img, size)
        vid.write(img)
    vid.release()
    return vid

def create_mnist_seq(mnist_data,n_act,batch_size,stack_len,num_mnist,num_l):
    bN = bin(28*(2*num_mnist+1))
    Nn = int(math.pow(2,len(bN)-4))
    mnist_seq = np.zeros([batch_size,stack_len,Nn,Nn])
    if num_l==1:
        mnist_maskb = np.zeros([batch_size,Nn,Nn])
    else:
        mnist_maskb = np.zeros([batch_size,Nn,Nn,2])
        
    for i in range(batch_size):
        if i%25==0:
            print('Stack '+str(i+1)+'/'+str(batch_size)+' for batch number created')
        mnist_stack,mnist_mask = create_neuro_mnist_stack(mnist_data,n_act,stack_len\
                                                          ,num_mnist,num_l)
        mnist_seq[i,:,:,:] = mnist_stack
        if num_l==1:
            mnist_maskb[i,:,:] = mnist_mask
        else:
            mnist_maskb[i,:,:,:] = mnist_mask
            
    return mnist_seq,mnist_maskb
    

