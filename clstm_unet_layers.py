#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 20 14:28:52 2019

@author: Waseem Abbas
"""
import tensorflow as tf
tf.reset_default_graph() 
def encoding_layer(cell_input,num_filters,k_size,p_size,strides,is_training,layer_num):
    in_shape = cell_input.shape
    ryi = in_shape[2];cxi = in_shape[3]
    with tf.name_scope("en_layer_clstm"+str(layer_num)):
        en_cell = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ryi,cxi,1], # size of input feeding into network (needed for the zero state)
                                     kernel_shape=[k_size,k_size], # for a 3 by 3 conv
                                     output_channels=num_filters)
    with tf.name_scope("en_rnn"+str(layer_num)):   
        with tf.variable_scope("rnn"+str(layer_num),reuse=tf.AUTO_REUSE):
            rnn_outputs, rnn_states = tf.nn.dynamic_rnn(en_cell, cell_input, dtype=cell_input.dtype)
            tf.get_variable_scope().reuse_variables()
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
    with tf.name_scope("de_layer_clstm"+str(layer_num)):
        de_cell = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ryi,cxi,1], # size of input feeding into network (needed for the zero state)
                                     kernel_shape=[k_size,k_size], # for a 3 by 3 conv
                                     output_channels=num_cfilters)
    with tf.name_scope("de_rnn"+str(layer_num)):   
        with tf.variable_scope("de_rnn"+str(layer_num),reuse=tf.AUTO_REUSE):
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

def out_layer(en_relu,num_labels):
    with tf.name_scope("out_cnn"):
        cnn_out = tf.layers.conv2d(inputs=en_relu, filters=num_labels, \
                                     kernel_size=[1,1], padding='same', activation=None)
        
    with tf.name_scope("out_sigmoid"):
        out = tf.nn.sigmoid(cnn_out)
        if num_labels==1:
            #out_shapet = tf.shape(out)[0]; 
            out_shape = out.shape; 
            bn = out_shape[0]; w = out_shape[1]; h = out_shape[2]
            out=tf.reshape(out,[tf.shape(out)[0],w,h])
            
            
        
    return out

def crop_and_concat(x1,x2):
    with tf.name_scope("crop_and_concat"):
        '''x1_shape = tf.shape(x1)
        x2_shape = tf.shape(x2)
        # offsets for the top left corner of the crop
        offsets = [0, (x1_shape[1] - x2_shape[1]) // 2, (x1_shape[2] - x2_shape[2]) // 2, 0]
        size = [-1, x2_shape[1], x2_shape[2], -1]
        x1_crop = tf.slice(x1, offsets, size)'''
        return tf.concat([x1, x2], 3)
    
    
    
def unet_end2end_layer(x_image,is_training):
    #tf.reset_default_graph()
    x_image = tf.to_float(x_image)
    
    #kernelSize = 3 # kernel size for filters
    #poolSize = 2 # pool size
    #strides = 2 # strides for pooling
    if len(x_image.shape)>4:
        bn,seq_length,r,c,num_filters = x_image.shape  
    else:
        bn,seq_length,r,c = x_image.shape
        num_filters  = 1
            
    rc = int(r)    
    ry = [rc,int(rc/2),int(rc/4),int(rc/8),int(rc/16),int(rc/32),int(rc/64)]
    cx = ry
    filtersu = [8,16,32,64,128,256,512]
    
    
    #########################################################################################
    ############################        Input layer        ##################################
    #########################################################################################
    with tf.name_scope("inputs_layer"):
        #x_image = tf.layers.average_pooling2d(inputs=x_image, pool_size=[2,2], strides=strides)
        x_image = tf.reshape(x_image, [-1, seq_length, ry[0], cx[0], num_filters])
    #########################################################################################
   
    
    if num_filters == 1:
        x_image = tf.layers.conv3d(inputs=x_image, filters=3, \
                                 kernel_size=[3,3,3], padding='same', activation=None) 


    
    #########################################################################################
    ############################     1st forward layer     ##################################
    #########################################################################################
    # x_image: seq_l * W * H * 1
    # rnn_out_copy1: seql*W*H*C
    # rnn_out_1: 
    rnn_out_copy1,rnn_states_copy1,rnn_out1,copy_layer1 = encoding_layer(x_image,\
                                                              filtersu[0],3,2,2,is_training,1)
    #########################################################################################
    
     
    
    
    #########################################################################################
    ############################     2nd forward layer     ##################################
    #########################################################################################
    rnn_out_copy2,rnn_states_copy2,rnn_out2,copy_layer2 = encoding_layer(rnn_out1,\
                                                              filtersu[1],3,2,2,is_training,2)
    #########################################################################################
    
        
        
    
    #########################################################################################
    ############################     3rd forward layer     ##################################
    #########################################################################################
    rnn_out_copy3,rnn_states_copy3,rnn_out3,copy_layer3 = encoding_layer(rnn_out2,\
                                                              filtersu[2],3,2,2,is_training,3)
    #########################################################################################
    
        
      
    #print(rnn_out_copy3.shape) 
    #########################################################################################
    ############################       Middle layer        ##################################
    #########################################################################################
    mid_out= middle_layer(copy_layer3,filtersu[3],3,2,2,is_training)
    #########################################################################################
    
    
    #print(mid_out.shape) 
    #print(copy_layer3.shape)
    #########################################################################################
    ############################     3rd backward layer     #################################
    #########################################################################################
    de_out2 = decoding_layer(rnn_out_copy3,rnn_states_copy3,copy_layer3,mid_out,filtersu[2],3,\
                   2,2,is_training,3)
    #########################################################################################
    
    
    
 
    #########################################################################################
    ############################     2nd backward layer     #################################
    #########################################################################################
    de_out1 = decoding_layer(rnn_out_copy2,rnn_states_copy2,copy_layer2,de_out2,filtersu[1],3,\
                   2,2,is_training,2)
    #########################################################################################
    
    
    
    
    #########################################################################################
    ############################     1st backward layer     #################################
    #########################################################################################      
    de_out0 = decoding_layer(rnn_out_copy1,rnn_states_copy1,copy_layer1,de_out1,filtersu[0],3,\
                   2,2,is_training,1)

    
    #########################################################################################
    
    #########################################################################################
    ############################        Output layer        #################################
    #########################################################################################
    out =out_layer(de_out0,num_labels=3)

    
    
    return out
    #########################################################################################