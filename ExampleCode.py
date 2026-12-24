#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  3 11:58:17 2019

@author: -
"""
import numpy as np
import tensorflow as tf
from CLSTM import tversky_loss
tf.reset_default_graph() 


def ssim_loss(img1,img2):
    ssimv=tf.image.ssim(img1,img2,1)
    ssimv = (ssimv+1)/2
    return 1-ssimv


batch_size = 25
timesteps = 10
shape = [512, 512]
kernel = [3, 3]
channels = 1
filters = 12
inputs = np.random.rand(25,50,512,512,1)
# Create a placeholder for videos.
p_inputs = tf.placeholder(tf.float32, [batch_size, timesteps] + shape + [channels])      
height =32;width = 24;
channel =1;hidden_num = 10;
networkConfig = {}
networkConfig['batchSize']=25
networkConfig['ry'] = 32; networkConfig['cx'] = 24
networkConfig['kernelSize']=3; networkConfig['seql']=10
networkConfig['poolSize']=2; networkConfig['strides']=2
networkConfig['filters'] = [32,64,128,256,512,512,512,512]

networkConfig['ry'] = [512,256,128,64,32]
networkConfig['cx'] = [512,256,128,64,32]
img1 = tf.placeholder(tf.float32, [512,512,3])
img2 = tf.placeholder(tf.float32, [512,512,3])
imgr1 = np.random.rand(512,512,3)
imgr11 = imgr1
imgr1[imgr1>0.5]=1
imgr1[imgr1<=0.5]=0

imgr2 = np.random.rand(512,512,3)+imgr1
imgr12 = imgr2
imgr2[imgr2>0.5]=1
imgr2[imgr2<=0.5]=0

ssim_index = ssim_loss(img1, img2)
t_index = tversky_loss(img1,img2)
from CLSTM import crnn_unet
with tf.Session(config=tf.ConfigProto(device_count={'GPU': 0})) as sess:
    sess.run(tf.global_variables_initializer())
    #out=crnn_unet(networkConfig, p_inputs)
    #print(out.shape)
    sloss= sess.run(ssim_index,feed_dict={img1: imgr11, img2: imgr12})
    print(sloss)
    tloss = sess.run(t_index,feed_dict={img1: imgr1, img2: imgr2})
    print(tloss)
    
  

    
    