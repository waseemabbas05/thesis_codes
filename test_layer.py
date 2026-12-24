#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 20 14:28:52 2019

@author: -
"""
import tensorflow as tf
import numpy as np
tf.reset_default_graph() 
def encoding_layer(cell_input,num_filters,k_size,p_size,strides,is_training,layer_num):
    in_shape = cell_input.shape
    ryi = in_shape[2];cxi = in_shape[3]
    with tf.name_scope("en_layer_clstm"+str(layer_num)):
        en_cell = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ryi,cxi,1], # size of input feeding into network (needed for the zero state)
                                     kernel_shape=[k_size,k_size], # for a 3 by 3 conv
                                     output_channels=num_filters)
    with tf.name_scope("en_rnn"+str(layer_num)):   
        with tf.variable_scope("rnn"+str(layer_num)):
            rnn_outputs, rnn_states = tf.nn.dynamic_rnn(en_cell, cell_input, dtype=cell_input.dtype)
            h_state = rnn_states[1]   


            
    with tf.name_scope("en_cnn"+str(layer_num)):
        cnn_out3 = tf.layers.conv3d(inputs=rnn_outputs, filters=num_filters, \
                                     kernel_size=[k_size,k_size,k_size], padding='same', activation=None)
        cnn_out2 = tf.layers.conv2d(inputs=h_state, filters=num_filters, \
                                     kernel_size=[k_size,k_size], padding='same', activation=None)
        cnn_out2 = tf.layers.conv2d(inputs=cnn_out2, filters=num_filters, \
                                     kernel_size=[k_size,k_size], padding='same', activation=None) 
        
    with tf.name_scope("en_downsample"+str(layer_num)):
        pool_out3 = tf.layers.average_pooling3d(inputs=cnn_out3, pool_size=[p_size,p_size,p_size], strides=strides)
        pool_out2 = tf.layers.average_pooling2d(inputs=cnn_out2, pool_size=[p_size,p_size], strides=strides)
        
    with tf.name_scope('en_bnorm'+str(layer_num)):
        #f_bnorm1 = tf.contrib.layers.batch_norm(inputs = pool1,is_training=is_training)
        en_bnorm3 = batch_norm(pool_out3, num_filters, is_training)
        en_bnorm2 = batch_norm(pool_out2, num_filters, is_training)
        
    with tf.name_scope("en_relu"+str(layer_num)):
        en_relu3 = tf.nn.leaky_relu(en_bnorm3,name=None,alpha = 0.15)
        en_relu2 = tf.nn.leaky_relu(en_bnorm2,name=None,alpha = 0.15)
        
    return rnn_outputs,rnn_states,en_relu3,en_relu2

def batch_norm(x, n_out, phase_train):
    """
    Batch normalization on convolutional maps.
    Ref.: http://stackoverflow.com/questions/33949786/how-could-i-use-batch-normalization-in-tensorflow
    Args:
        x:           Tensor, 4D BHWD input maps
        n_out:       integer, depth of input maps
        phase_train: boolean tf.Varialbe, true indicates training phase
        scope:       string, variable scope
    Return:
        normed:      batch-normalized maps
    """
    with tf.variable_scope('bn'):
        beta = tf.Variable(tf.constant(0.0, shape=[n_out]),
                                     name='beta', trainable=True)
        gamma = tf.Variable(tf.constant(1.0, shape=[n_out]),
                                      name='gamma', trainable=True)
        batch_mean, batch_var = tf.nn.moments(x, [0,1,2], name='moments')
        ema = tf.train.ExponentialMovingAverage(decay=0.5)

        def mean_var_with_update():
            ema_apply_op = ema.apply([batch_mean, batch_var])
            with tf.control_dependencies([ema_apply_op]):
                return tf.identity(batch_mean), tf.identity(batch_var)

        mean, var = tf.cond(phase_train,
                            mean_var_with_update,
                            lambda: (ema.average(batch_mean), ema.average(batch_var)))
        normed = tf.nn.batch_normalization(x, mean, var, beta, gamma, 1e-3)
    return normed


def decoding_layer(cell_input,cell_state,en_copy,de_relu,num_filters,k_size,\
                   p_size,strides,is_training,layer_num):
    in_shape = cell_input.shape
    ryi = in_shape[2];cxi = in_shape[3]
    num_cfilters = cell_input.shape[4]
    print(in_shape)
    with tf.name_scope("de_layer_clstm"+str(layer_num)):
        de_cell = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ryi,cxi,1], # size of input feeding into network (needed for the zero state)
                                     kernel_shape=[k_size,k_size], # for a 3 by 3 conv
                                     output_channels=num_cfilters)
    with tf.name_scope("de_rnn"+str(layer_num)):   
        with tf.variable_scope("de_rnn"+str(layer_num)):
            rnn_output, rnn_state = tf.nn.dynamic_rnn(de_cell, cell_input, initial_state=cell_state,dtype=cell_input.dtype)
            h_state = rnn_state[1]   
    
            
    with tf.name_scope("de_cnn"+str(layer_num)):
        cnn_out2 = tf.layers.conv2d(inputs=h_state, filters=num_filters, \
                                     kernel_size=k_size, padding='same', activation=None)

    with tf.name_scope("de_copy1"+str(layer_num)):
        de_copy1 = crop_and_concat(en_copy,de_relu)
        
    with tf.name_scope("layer_dcnn"+str(layer_num)):
        dconv = tf.layers.conv2d_transpose(inputs=de_copy1,filters=num_filters,\
            kernel_size=[k_size,k_size],strides=(2, 2),padding='same',activation=None)
        
    with tf.name_scope("r_copy"+str(layer_num)):
        de_copy2 = crop_and_concat(dconv,cnn_out2)
        
    
    with tf.name_scope("copy_cnn"+str(layer_num)):
        cnn_copy2 = tf.layers.conv2d(inputs=de_copy2, filters=num_filters, \
                                     kernel_size=k_size, padding='same', activation=None)
        
    with tf.name_scope("r_bnorm"+str(layer_num)):
        #r_bnorm1 = tf.contrib.layers.batch_norm(inputs = x_imaged1,is_training=is_training)
        
        de_bnorm = batch_norm(cnn_copy2, cnn_copy2.shape[3], is_training)
        
    with tf.name_scope("r_relu"+str(layer_num)):
        de_relu = tf.nn.leaky_relu(de_bnorm,name=None,alpha = 0.15)
        
    return de_relu

def middle_layer(en_relu,num_filters,k_size,p_size,strides,is_training):
    '''in_shape = en_relu.shape
    en_relu = tf.reshape(en_relu,[in_shape[0],in_shape[2],in_shape[3],in_shape[4]])'''
    with tf.name_scope("mid_cnn"):
        cnn_out = tf.layers.conv2d(inputs=en_relu, filters=num_filters, \
                                     kernel_size=k_size, padding='same', activation=None)
        cnn_out = tf.layers.conv2d(inputs=cnn_out, filters=num_filters, \
                                     kernel_size=k_size, padding='same', activation=None) 
        
    '''with tf.name_scope("mid_dcnn"):
        cnn_out = tf.layers.conv2d_transpose(inputs=cnn_out,filters=num_filters,\
            kernel_size=[k_size,k_size],strides=(2, 2),padding='same',activation=None)
          ''' 
    with tf.name_scope('mid_bnorm'):
        #f_bnorm1 = tf.contrib.layers.batch_norm(inputs = pool1,is_training=is_training)
        mid_bnorm = batch_norm(cnn_out, num_filters, is_training)
        
    with tf.name_scope("mid_relu"):
        mid_relu = tf.nn.leaky_relu(mid_bnorm,name=None,alpha = 0.15)
        
    return mid_relu

def crop_and_concat(x1,x2):
    with tf.name_scope("crop_and_concat"):
        '''x1_shape = tf.shape(x1)
        x2_shape = tf.shape(x2)
        # offsets for the top left corner of the crop
        offsets = [0, (x1_shape[1] - x2_shape[1]) // 2, (x1_shape[2] - x2_shape[2]) // 2, 0]
        size = [-1, x2_shape[1], x2_shape[2], -1]
        x1_crop = tf.slice(x1, offsets, size)'''
        return tf.concat([x1, x2], 3)