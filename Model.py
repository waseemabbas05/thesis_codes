#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan  1 10:36:50 2019

@author: - Waseem Abbas
"""


import tensorflow as tf
import numpy as np
import datetime
import os

def crnn_unet(networkConfig, x_image, keep_rate=0.7, seed=None):
    #networkConfig = config['networkConfig']
    
    kernelSize = networkConfig['kernelSize'] # kernel size for filters
    poolSize = networkConfig['poolSize'] # pool size
    strides = networkConfig['strides'] # strides for pooling
    ry = networkConfig['ry'] # number of rows (height if videos)
    cx = networkConfig['cx'] # number of columns (width of videos)
    seql = networkConfig['seql'] # depth (number of time steps in) videos
    
    with tf.name_scope("layer_crnn"):
        cell = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry,cx,1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=seql) # number of feature maps
        (outputs, state) = tf.nn.dynamic_rnn(cell, x_image, time_major=False, dtype=tf.float32) 
        x_image = state[0] 
 
    with tf.name_scope("layer_cnn1"):
        
        conv1 = tf.layers.conv2d(inputs=x_image, filters=networkConfig['layer1ConvFilters'], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        pool1 = tf.layers.average_pooling2d(inputs=conv1, pool_size=[poolSize, poolSize], strides=strides)

        
    with tf.name_scope("layer_cnn2"):

        conv2 = tf.layers.conv2d(inputs=pool1, filters=networkConfig['layer2ConvFilters'], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        pool2 = tf.layers.average_pooling2d(inputs=conv2, pool_size=[ poolSize, poolSize], strides=strides)
       
        
    with tf.name_scope("layer_cnn3"):
        conv3 = tf.layers.conv2d(inputs=pool2, filters=networkConfig['layer3ConvFilters'], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        pool3 = tf.layers.average_pooling2d(inputs=conv3, pool_size=[poolSize, poolSize], strides=strides)
    
    with tf.name_scope("layer_cnn4"):
        conv4 = tf.layers.conv2d(inputs=pool3, filters=networkConfig['layer4ConvFilters'], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        pool4 = tf.layers.average_pooling2d(inputs=conv4, pool_size=[poolSize, poolSize], strides=strides)
    
    with tf.name_scope("layer_cnn5"):
        conv5 = tf.layers.conv2d(inputs=pool4, filters=networkConfig['layer5ConvFilters'], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)
        pool5 = tf.layers.average_pooling2d(inputs=conv5, pool_size=[poolSize, poolSize], strides=strides)
   
    
    with tf.name_scope("layer_dccn5"):
        dconv5 = tf.layers.conv2d_transpose(inputs=pool5,filters=networkConfig['layer5ConvFilters'],
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
   
    with tf.name_scope("layer_copy5"):
        copy5 = crop_and_concat(pool4,dconv5)
    
    with tf.name_scope("layer_dccn4"):
        dconv4 = tf.layers.conv2d_transpose(inputs=copy5,filters=networkConfig['layer4ConvFilters'],
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
    
    with tf.name_scope("layer_copy4"):
        copy4 = crop_and_concat(pool3,dconv4)
        
    with tf.name_scope("layer_dccn3"):
        dconv3 = tf.layers.conv2d_transpose(inputs=copy4,filters=networkConfig['layer3ConvFilters'],
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
    
    with tf.name_scope("layer_copy3"):
        copy3 = crop_and_concat(pool2,dconv3)
        
    with tf.name_scope("layer_dccn2"):
        dconv2 = tf.layers.conv2d_transpose(inputs=copy3,filters=networkConfig['layer2ConvFilters'],
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
    
    with tf.name_scope("layer_copy2"):
        copy2 = crop_and_concat(pool1,dconv2)
        
    with tf.name_scope("layer_dccn1"):
        dconv1 = tf.layers.conv2d_transpose(inputs=copy2,filters=networkConfig['layer1ConvFilters'],
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
    
    
    with tf.name_scope("batch_norm"):
        cnn3d_bn = tf.layers.batch_normalization(inputs=pool5, training=True)
       
    with tf.name_scope("fully_con"):
        flattening = tf.reshape(cnn3d_bn, [-1, 8*8*128])
        dense = tf.layers.dense(inputs=flattening, units=networkConfig['outputUnits'], activation=tf.nn.relu)
        dropout = tf.layers.dropout(inputs=dense, rate=keep_rate, training=True)
        
    with tf.name_scope("y_conv"):
        y_conv = tf.layers.dense(inputs=dropout, units=2)
    return y_conv
	

def crop_and_concat(x1,x2):
    with tf.name_scope("crop_and_concat"):
        x1_shape = tf.shape(x1)
        x2_shape = tf.shape(x2)
        # offsets for the top left corner of the crop
        offsets = [0, (x1_shape[1] - x2_shape[1]) // 2, (x1_shape[2] - x2_shape[2]) // 2, 0]
        size = [-1, x2_shape[1], x2_shape[2], -1]
        x1_crop = tf.slice(x1, offsets, size)
        return tf.concat([x1_crop, x2], 3)


def train_neural_network(config,Folders,foldersTest,learning_rate, keep_rate, epochs, batch_size):

    #x_input = x_train_data; y_input = y_train_data;
    cubeSize = config['resizedCubeSize']
    networkConfig = config['networkConfig']
    tubeDepth = config['tubeDepth']
    with tf.name_scope('inputs'):
        x_input = tf.placeholder(tf.float32, shape=[None, cubeSize, cubeSize, tubeDepth])
        y_input = tf.placeholder(tf.float32, shape=[None, 2]) 
    with tf.name_scope("cross_entropy"):
        [prediction ,poollayeroutput]= cnn_model(networkConfig, x_input, keep_rate, seed=1)
        cost = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=prediction, labels=y_input))
                              
    with tf.name_scope("training"):
        #optimizer = tf.train.AdamOptimizer(learning_rate).minimize(cost)
        optimizer = tf.train.GradientDescentOptimizer(learning_rate=0.001).minimize(cost)


              
    correct = tf.equal(tf.argmax(tf.nn.softmax(prediction), 1), tf.argmax(y_input, 1))
    accuracy = tf.reduce_mean(tf.cast(correct, 'float'))
    
        
#    a=np.zeros([1,1])
#    np.save('tempAcc.npy',a)
    #gpu_options = tf.GPUOptions(per_process_gpu_memory_fraction=0.9,allow_growth=True)
        # Launch the graph
    #with tf.Session(graph=self.graph, config=tf.ConfigProto(gpu_options=gpu_options)) as sess:
    #imgBatchCount = config['imgBatchCount']
    #fi = config['fi']
    