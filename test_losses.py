#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  3 11:58:17 2019

@author: -
"""
import time
import numpy as np
import tensorflow as tf
from clstm_deprecated import tversky_loss
from clstm_deprecated import crnn_unet
from clstm_deprecated import ssim_loss
tf.reset_default_graph() 




t1=time.time()
batch_size = 50
timesteps = 10
shape = [512, 512]
kernel = [3, 3]
channels = 10
filters = 12
inputs = np.random.rand(5,10,512,512,1)
# Create a placeholder for videos.
p_inputs = tf.placeholder(tf.float32, [batch_size, timesteps] + shape + [channels])      
height =32;width = 24;
channel =1;hidden_num = 10;
'''networkConfig = {}
networkConfig['batchSize']=25
networkConfig['ry'] = 32; networkConfig['cx'] = 24
networkConfig['kernelSize']=3; networkConfig['seql']=10
networkConfig['poolSize']=2; networkConfig['strides']=2
networkConfig['filters'] = [32,64,128,256,512,512,512,512]

networkConfig['ry'] = [512,256,128,64,32]
networkConfig['cx'] = [512,256,128,64,32]'''


imgt1 = tf.placeholder(tf.float32, [512,512,3])
imgt2 = tf.placeholder(tf.float32, [512,512,3])

img1 = tf.placeholder(tf.float64, [5,512,512,3])
img2 = tf.placeholder(tf.float64, [5,512,512,3])
img3=img2[0,:,:,1]
imgr1 = np.random.rand(5,512,512,3)
imgr11 = imgr1
imgr1[imgr1>0.5]=1
imgr1[imgr1<=0.5]=0

imgr2 = np.random.rand(5,512,512,3)
imgr12 = imgr2
imgr2[imgr2>0.5]=1
imgr2[imgr2<=0.5]=0
imgr2=imgr2

ssim_index = ssim_loss(img1, img2)
t_index = tversky_loss(img1,img2)
#t_out = crnn_unet(p_inputs)
tloss = np.zeros([50,1])
x_seq = tf.placeholder(tf.float64, [5,10,512,512])

coutf = crnn_unet(x_seq)
xn = np.random.rand(5,10,512,512)
#with tf.Session() as sess:
with tf.Session(config=tf.ConfigProto(device_count={'GPU': 0})) as sess:
    sess.run(tf.global_variables_initializer())
    #out=sess.run(t_out,feed_dict={p_inputs:inputs})
    #print(out.shape)
    #sloss= sess.run(ssim_index,feed_dict={img1: imgr1, img2: imgr2})
    #sloss=np.reshape(sloss,[50,1])
    #print(sloss)
    #tloss=sess.run(t_index,feed_dict={img1: imgr1, img2: imgr2})
    print('manhoos')
    cout = sess.run(coutf,feed_dict={x_seq:xn})
    print('out: '+str(cout.shape))
    '''for i in range(2):
        tloss[i] = sess.run(t_index,feed_dict={imgt1: imgr1[1:5,:,:,:], imgt2: imgr2[1:5,:,:,:]})
        print('tloss: '+str(tloss[i])+', sloss: '+str(sloss[i]))
        time.sleep(0.2)'''
    
t2=time.time()
print('time elapsed: ' +str(t2-t1)) 
  

    
    