#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan  1 10:36:50 2019

@author: - Waseem Abbas
"""


import tensorflow as tf
from tensorflow.python.util import nest
#tf.reset_default_graph() 
def crnn_unet(x_image,is_training):
    #tf.reset_default_graph()
    x_image = tf.to_float(x_image)
    #input_layer = tf.to_float(features["x"])
    #x_mask = tf.to_float(features["x"])
    #x_mask=labels
    #networkConfig = config['networkConfig']
    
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
    seq_length = 5
    ry = [256,128,64,32,16]
    cx = [256,128,64,32,16]
    filtersu = [16,32,64,128,256,512,512]
    
    print(x_image.shape)
    #########################################################################################
    ############################        Input layer        ##################################
    #########################################################################################
    with tf.name_scope("inputs_layer"):
        x_image = tf.reshape(x_image, [-1, seq_length, 512, 512, 1])
        print(x_image.shape) 
        x_image = tf.layers.average_pooling3d(inputs=x_image, pool_size=[1,poolSize, poolSize], strides=[1,2,2])
        
    #########################################################################################
    
    
    
    
    #########################################################################################
    ############################     1st forward layer     ##################################
    #########################################################################################
    with tf.name_scope("layer_clstm1"):
        cell1 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[0],cx[0],1], # size of input feeding into network (needed for the zero state)
                                     kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                     output_channels=filtersu[0])
    with tf.name_scope("f_rnn1"):   
        with tf.variable_scope("rnn1"):
            outputs1, state1 = tf.nn.dynamic_rnn(cell1, x_image, dtype=x_image.dtype)
        
    with tf.name_scope("f_cnn1"):
        cnn1 = tf.layers.conv3d(inputs=outputs1, filters=filtersu[0], \
                                 kernel_size=[3,3,3], padding='same', activation=None)
        cnn1 = tf.layers.conv3d(inputs=cnn1, filters=filtersu[1], \
                                 kernel_size=[3,3,3], padding='same', activation=None) 
        
    with tf.name_scope("f_downsample1"):
        #pool1 = tf.layers.average_pooling2d(inputs=cnn1, pool_size=[poolSize, poolSize], strides=strides)
        poolc1 = tf.layers.average_pooling3d(inputs=cnn1, pool_size=[1,poolSize, poolSize], strides=[1,2,2])
        print(poolc1.shape)
    with tf.name_scope('f_bnorm1'):
        #f_bnorm1 = tf.contrib.layers.batch_norm(inputs = pool1,is_training=is_training)
        f_bnormc1 = batch_norm(poolc1, filtersu[1], is_training)
        
    with tf.name_scope("f_relu1"):
        f_reluc1 = tf.nn.leaky_relu(f_bnormc1,name=None,alpha = 0.15)
    

    
    #########################################################################################
    ############################     2nd forward layer     ##################################
    #########################################################################################
    with tf.name_scope("layer_clstm2"):
        cell2 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[1],cx[1],1], # size of input feeding into network (needed for the zero state)
                                     kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                     output_channels=filtersu[1])
    
    with tf.name_scope("f_rnn2"):  
        with tf.variable_scope("rnn2"):
            outputs2, state2 = tf.nn.dynamic_rnn(cell2, f_reluc1, dtype=f_reluc1.dtype)
      
    with tf.name_scope("f_cnn2"):
        cnn2 = tf.layers.conv3d(inputs=outputs2, filters=filtersu[1], \
                                 kernel_size=[3,3,3], padding='same', activation=None)
        cnn2 = tf.layers.conv3d(inputs=cnn2, filters=filtersu[2], \
                                 kernel_size=[3,3,3], padding='same', activation=None) 
        
    with tf.name_scope("f_downsample2"):
        poolc2 = tf.layers.average_pooling3d(inputs=cnn2, pool_size=[1,poolSize, poolSize], strides=[1,2,2])
        
    with tf.name_scope('f_bnorm2'):
        #f_bnorm2 = tf.contrib.layers.batch_norm(inputs = pool2,is_training=is_training)
        f_bnormc2 = batch_norm(poolc2, filtersu[2], is_training)
        
    with tf.name_scope("f_relu2"):
        f_reluc2 = tf.nn.leaky_relu(f_bnormc2,name=None,alpha = 0.15)
    

 
    #########################################################################################
    ############################     2nd backward layer     #################################
    #########################################################################################
    with tf.name_scope("layer_dcnn2"):
        dconv2 = tf.layers.conv3d_transpose(inputs=f_reluc2,filters=filtersu[2],\
            kernel_size=[kernelSize,kernelSize,kernelSize],strides=(1,2, 2),padding='same',activation=None)
        
    
    with tf.name_scope("r_copy2"):
        copy2 = crop_and_concat(f_reluc1,dconv2)

        
    with tf.name_scope("layer_dclstm2"):
        celld2 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[1],cx[1],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[1])    
    with tf.name_scope("r_rnn2"):
        with tf.variable_scope("drnn2"):
            outputsd2, stated2 = tf.nn.dynamic_rnn(celld2, copy2,initial_state = state2, dtype=copy2.dtype)
            #x_imaged2 = stated2[0] 

    
    with tf.name_scope('r_bnorm2'):
        #r_bnorm2 = tf.contrib.layers.batch_norm(inputs = x_imaged2,is_training=is_training)
        r_bnorm2 = batch_norm(outputsd2, filtersu[1], is_training)
        
    with tf.name_scope("r_relu2"):
        r_relu2 = tf.nn.leaky_relu(r_bnorm2,name=None,alpha = 0.15)
    #########################################################################################
    
    
    
    
    #########################################################################################
    ############################     1st backward layer     #################################
    #########################################################################################      
    with tf.name_scope("layer_dcnn1"):
        dconv1 = tf.layers.conv3d_transpose(inputs=r_relu2,filters=filtersu[1],\
            kernel_size=[kernelSize,kernelSize,kernelSize],strides=(1,2, 2),padding='same',activation=None)
        
    
        
    with tf.name_scope("layer_dclstm1"):
        celld1 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[0],cx[0],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[0])    
    with tf.name_scope("r_rnn1"):
        with tf.variable_scope("drnn1"):
            outputsd1, stated1 = tf.nn.dynamic_rnn(celld1, dconv1,initial_state = state1, dtype=dconv1.dtype)
            x_imaged1 = stated1[0]
    
    with tf.name_scope('r_bnorm1'):
        #r_bnorm1 = tf.contrib.layers.batch_norm(inputs = x_imaged1,is_training=is_training)
        r_bnorm1 = batch_norm(x_imaged1, filtersu[0], is_training)
        
    with tf.name_scope("r_relu1"):
        r_relu1 = tf.nn.leaky_relu(r_bnorm1,name=None,alpha = 0.15)
   #########################################################################################
   
   
   

    #########################################################################################
    ############################        Output layer        #################################
    #########################################################################################
    with tf.name_scope("layer_dcnn0"):
        dconv0 = tf.layers.conv2d_transpose(inputs=r_relu1,filters=filtersu[0],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
        
        
    with tf.name_scope('r_bnorm0'):
        #r_bnorm0 = tf.contrib.layers.batch_norm(inputs = dconv0,is_training=is_training)
        r_bnorm0 = batch_norm(dconv0, filtersu[0], is_training)

    with tf.name_scope("layer_outcnn"):
        outl = tf.layers.conv2d(inputs=r_bnorm0, filters=2, \
                                 kernel_size=[1,1], padding='same', activation=None)
    
    with tf.name_scope("out_sigmoid"):
        #out = tf.nn.softmax(outl,axis=3)
        out = tf.nn.sigmoid(outl)

    print('inputs shape: '+str(x_image.shape))
    print('1st clstm outputs shape: '+str(outputs1.shape))
    print('2nd clstm outputs shape: '+str(outputs2.shape))
    print('copy shape: '+str(copy2.shape))
    print('out shape: '+str(out.shape))
    return out,tf.reduce_max(f_bnormc1),tf.reduce_max(r_bnorm1),tf.reduce_max(r_bnorm0)
    #########################################################################################
    

    


def crop_and_concat(x1,x2):
    ch = len(x1.shape)-1
    with tf.name_scope("crop_and_concat"):
        return tf.concat([x1, x2], ch)
    


def tversky(y_true, y_pred):
    y_true_pos = tf.to_float(y_true)
    y_pred_pos = tf.to_float(y_pred)
    smooth = 0.001
    #y_true_pos = tf.layers.Flatten()(y_true_pos)
    #y_pred_pos = tf.layers.Flatten()(y_pred_pos)
    
    #y_true_pos = y_true
    #y_pred_pos = y_pred
    '''true_pos = tf.math.reduce_sum(tf.math.multiply(y_true_pos , y_pred_pos),1)
    false_neg = tf.math.reduce_sum(tf.math.multiply(y_true_pos , (1-y_pred_pos)),1)
    false_pos = tf.math.reduce_sum(tf.math.multiply((1-y_true_pos),y_pred_pos),1)'''
    true_pos = tf.reduce_sum(tf.multiply(y_true_pos , y_pred_pos),[1,2,3])
    false_neg = tf.reduce_sum(tf.multiply(y_true_pos , (1-y_pred_pos)),[1,2,3])
    false_pos = tf.reduce_sum(tf.multiply((1-y_true_pos),y_pred_pos),[1,2,3])
    true_neg = tf.reduce_sum(tf.multiply((1-y_true_pos),(1-y_pred_pos)),[1,2,3])
    alpha = 0.0003
    tvloss = (true_pos +smooth)/(true_pos + alpha*false_neg + (1-alpha)*false_pos + smooth)
    return tf.reduce_mean(tvloss),true_pos,true_neg,false_pos,false_neg
    #return tvloss

def tversky_loss(y_truei, y_predi):
    y_true = tf.one_hot(tf.argmax(y_truei,axis=3),axis=3,on_value=1,off_value=0,depth=3)
    y_pred = tf.one_hot(tf.argmax(y_predi,axis=3),axis=3,on_value=1,off_value=0,depth=3)
    #y_true = tf.cast(y_true + 0.3, tf.int32)
    #y_pred = tf.cast(y_pred + 0.3, tf.int32)
    tvloss,true_pos,true_neg,false_pos,false_neg = tversky(y_true,y_pred)
    return 1-tvloss,true_pos,true_neg,false_pos,false_neg

def ssim_loss(img1,img2):
    img1 = tf.to_float(img1)
    img2 = tf.to_float(img2)
    ssimv=tf.image.ssim(img1,img2,max_val=1.0)
    ssimv = tf.divide(tf.add(ssimv,1),2)
    ssimvr = tf.subtract(1.0,ssimv)
    #return 1-ssimvr
    return 1-tf.reduce_mean(ssimvr)

def combo_loss(x_mask,pred,alpha):
    x_mask = tf.to_float(x_mask)
    pred = tf.to_float(pred)
    tl,_,_,_,_=tversky_loss(x_mask, pred)
    return (1-alpha)*ssim_loss(x_mask,pred)+(alpha)*tl
    return ssim_loss(x_mask,pred)

def wce_loss(x_mask,pred):
    x_mask = tf.nn.softmax(x_mask,axis=2)
    lossv = tf.nn.weighted_cross_entropy_with_logits(
    x_mask,
    pred,
    0.7,
    name=None
    )
    return lossv


def _with_flat_batch(flat_batch_fn):
    def fn(x, *args, **kwargs):
        shape = tf.shape(x)
        flat_batch_x = tf.reshape(x, tf.concat([[-1], shape[-3:]], axis=0))
        flat_batch_r = flat_batch_fn(flat_batch_x, *args, **kwargs)
        r = nest.map_structure(lambda x: tf.reshape(x, tf.concat([shape[:-3], x.shape[1:]], axis=0)),
                               flat_batch_r)
        return r
    return fn

def batch_norm(x, n_out, phase_train):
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

def focal_loss(targets,y_pred):
    alpha=0.25; gamma=2
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1 - tf.keras.backend.epsilon())
    logits = tf.log(y_pred / (1 - y_pred))
    weight_a = alpha * (1 - y_pred) ** gamma * targets
    weight_b = (1 - alpha) * y_pred ** gamma * (1 - targets)
    
    loss =  (tf.log1p(tf.exp(-tf.abs(logits))) + tf.nn.relu(-logits)) * (weight_a + weight_b) + logits * weight_b 
    return tf.reduce_mean(loss)

def hinge_loss(targets,y_pred):
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1 - tf.keras.backend.epsilon())
    logits = logits = tf.log(y_pred / (1 - y_pred))
    hloss=tf.losses.hinge_loss(
    targets,
    logits,
    weights=1.0
    )
    return tf.reduce_mean(hloss)



