#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan  1 10:36:50 2019

@author: - Waseem Abbas
"""


import tensorflow as tf
from clstm_unet_layers import encoding_layer
from clstm_unet_layers import middle_layer
from clstm_unet_layers import decoding_layer
from clstm_unet_layers import out_layer
from tensorflow.python.util import nest
from clstm_unet_layers import unet_end2end_layer   
tf.reset_default_graph() 
def unet_end2end(x_img,x_img_sum,is_training):
    x_img_sum_listj = tf.unstack(x_img_sum)
    x_img_sum_listi = tf.unstack(x_img_sum)
    for i in range(8):
        for j in range(8):
            seqn = i*8+j
            print(x_img[:,:,:,:,seqn].shape)
            temp_tensorj = unet_end2end_layer(x_img[:,:,:,:,seqn],is_training)
            x_img_sum_listj[j] = temp_tensorj
        x_img_sum = tf.stack(x_img_sum_listj)
        temp_tensori = unet_end2end_layer(x_img_sum,is_training)
        x_img_sum_listi[i] = temp_tensori
    x_img_sum = tf.stack(x_img_sum_listj)
    out = unet_end2end_layer(x_img_sum,is_training)
    #return unet_end2end_layer(x_img_sum,is_training)
    return out
    
        
    


        
      


        
    



