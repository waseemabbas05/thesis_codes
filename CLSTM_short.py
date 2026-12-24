#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan  1 10:36:50 2019

@author: - Waseem Abbas
"""


import tensorflow as tf
tf.reset_default_graph()
def crnn_unet(x_image):
    
    x_image = tf.to_float(x_image)

    
    '''kernelSize = networkConfig['kernelSize'] # kernel size for filters
    poolSize = networkConfig['poolSize'] # pool size
    strides = networkConfig['strides'] # strides for pooling
    ry = networkConfig['ry'] # number of rows (height of videos)
    cx = networkConfig['cx'] # number of columns (width of videos)
    timesteps = networkConfig['seql'] # depth (number of time steps in) videos
    batchSize = networkConfig['batchSize']
    ry = networkConfig['ry']
    ry = networkConfig['cx']
    filtersu = networkConfig['filters']'''
    
    kernelSize = 3 # kernel size for filters
    poolSize = 2 # pool size
    strides = 2 # strides for pooling
    ry = 512 # number of rows (height of videos)
    cx = 512 # number of columns (width of videos)
    ry = [512,256,128,64,32]
    cx = [512,256,128,64,32]
    filtersu = [32,64,128,256,512,512,512,512]
    
    
    x_image = tf.reshape(x_image, [-1, 10, ry[0], cx[0], 1])
    print(x_image.shape)
    with tf.name_scope("layer_clstm1"):
        with tf.variable_scope("rnn1"):
            cell1 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[0],cx[0],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[3,3], # for a 3 by 3 conv
                                         output_channels=filtersu[0])
        
        
            outputs1, state1 = tf.nn.dynamic_rnn(cell1, x_image, dtype=x_image.dtype)
            x_image1 = state1[0]      
        conv1 = tf.layers.conv2d(inputs=x_image1, filters=filtersu[0], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        pool1 = tf.layers.average_pooling2d(inputs=conv1, pool_size=[poolSize, poolSize], strides=strides)
        print(pool1.shape)
        
    with tf.name_scope("layer_clstm2"): 
        conv2 = tf.layers.conv2d(inputs=pool1, filters=filtersu[1], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        pool2 = tf.layers.average_pooling2d(inputs=conv2, pool_size=[poolSize, poolSize], strides=strides)
        print(pool2.shape)
        
    with tf.name_scope("layer_clstm3"): 
        conv3 = tf.layers.conv2d(inputs=pool2, filters=filtersu[2], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        pool3 = tf.layers.average_pooling2d(inputs=conv3, pool_size=[poolSize, poolSize], strides=strides)
        print(pool3.shape)
        
    with tf.name_scope("layer_clstm4"):
 
        conv4 = tf.layers.conv2d(inputs=pool3, filters=filtersu[3], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        pool4 = tf.layers.average_pooling2d(inputs=conv4, pool_size=[poolSize, poolSize], strides=strides)
        print(pool4.shape)
        
    with tf.name_scope("layer_clstm5"):
        conv5 = tf.layers.conv2d(inputs=pool4, filters=filtersu[4], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        pool5 = tf.layers.average_pooling2d(inputs=conv5, pool_size=[poolSize, poolSize], strides=strides)
        print(pool5.shape)
    
        
        
        
    with tf.name_scope("layer_cnn1"):     
        conv6 = tf.layers.conv2d(inputs=pool5, filters=filtersu[5], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        conv7 = tf.layers.conv2d(inputs=conv6, filters=filtersu[6], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        conv8 = tf.layers.conv2d(inputs=conv7, filters=filtersu[7], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        
        pool6 = tf.layers.average_pooling2d(inputs=conv8, pool_size=[poolSize, poolSize], strides=strides)
        print(pool6.shape)
        
    with tf.name_scope("layer_dccn5"):
        dconv5 = tf.layers.conv2d_transpose(inputs=pool6,filters=filtersu[5],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
        copy5 = crop_and_concat(pool5,dconv5)
        copy_conv5 = tf.layers.conv2d(inputs=copy5, filters=filtersu[5], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        
        print(copy_conv5.shape)
    
    with tf.name_scope("layer_dccn4"):
        dconv4 = tf.layers.conv2d_transpose(inputs=copy_conv5,filters=filtersu[4],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
        copy4 = crop_and_concat(pool4,dconv4)
        copy_conv4 = tf.layers.conv2d(inputs=copy4, filters=filtersu[4], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        print(copy_conv4.shape)
        
    with tf.name_scope("layer_dccn3"):
        dconv3 = tf.layers.conv2d_transpose(inputs=copy_conv4,filters=filtersu[3],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
        copy3 = crop_and_concat(pool3,dconv3)
        copy_conv3 = tf.layers.conv2d(inputs=copy3, filters=filtersu[3], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        print(copy_conv3.shape)
        
    with tf.name_scope("layer_dccn2"):
        dconv2 = tf.layers.conv2d_transpose(inputs=copy_conv3,filters=filtersu[2],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
        copy2 = crop_and_concat(pool2,dconv2)
        copy_conv2 = tf.layers.conv2d(inputs=copy2, filters=filtersu[2], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        print(copy_conv2.shape)
        
        
    with tf.name_scope("layer_dccn1"):
        dconv1 = tf.layers.conv2d_transpose(inputs=copy_conv2,filters=filtersu[1],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
        copy1 = crop_and_concat(pool1,dconv1)
        copy_conv1 = tf.layers.conv2d(inputs=copy1, filters=filtersu[1], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        print(copy_conv1.shape)
        
        
    with tf.name_scope("layer_dccn0"):
        dconv0 = tf.layers.conv2d_transpose(inputs=copy_conv1,filters=filtersu[0],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
        copy0 = dconv0
        copy_conv0 = tf.layers.conv2d(inputs=copy0, filters=filtersu[0], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        print(copy_conv0.shape)
    
    
    with tf.name_scope("layer_output"):
        conv_out0 = tf.layers.conv2d(inputs=copy_conv0, filters=16, \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        conv_out1 = tf.layers.conv2d(inputs=conv_out0, filters=8, \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        conv_out2 = tf.layers.conv2d(inputs=conv_out1, filters=3, \
                                 kernel_size=[1,1], padding='same', activation=tf.nn.relu)
    print(conv_out2.shape)
    return conv_out2  
     

    

def crop_and_concat(x1,x2):
    with tf.name_scope("crop_and_concat"):
        x1_shape = tf.shape(x1)
        x2_shape = tf.shape(x2)
        # offsets for the top left corner of the crop
        offsets = [0, (x1_shape[1] - x2_shape[1]) // 2, (x1_shape[2] - x2_shape[2]) // 2, 0]
        size = [-1, x2_shape[1], x2_shape[2], -1]
        x1_crop = tf.slice(x1, offsets, size)
        return tf.concat([x1_crop, x2], 3)


def tversky(y_true, y_pred):
    smooth = 0.001
    y_true_pos = tf.layers.Flatten()(y_true)
    y_pred_pos = tf.layers.Flatten()(y_pred)
    
    #y_true_pos = y_true
    #y_pred_pos = y_pred
    true_pos = tf.math.reduce_sum(tf.math.multiply(y_true_pos , y_pred_pos),1)
    false_neg = tf.math.reduce_sum(tf.math.multiply(y_true_pos , (1-y_pred_pos)),1)
    false_pos = tf.math.reduce_sum(tf.math.multiply((1-y_true_pos),y_pred_pos),1)
    alpha = 0.01
    return (true_pos + smooth)/(true_pos + alpha*false_neg + (1-alpha)*false_pos + smooth)
    #return true_pos

def tversky_loss(y_true, y_pred):
    return 1-tversky(y_true,y_pred)

def ssim_loss(img1,img2):
    ssimv=tf.image.ssim(img1,img2,1)
    ssimv = tf.math.divide(tf.math.add(ssimv,1),2)
    ssimvr = tf.math.subtract(1.0,ssimv)
    return ssimvr