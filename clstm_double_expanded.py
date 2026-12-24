#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan  1 10:36:50 2019

@author: - Waseem Abbas
"""


import tensorflow as tf
from tensorflow.python.util import nest
#tf.reset_default_graph() 
def crnn_unet(x_image):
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
    #timesteps = 10 # depth (number of time steps in) videos
    batchSize = 5
    ry = [512,256,128,64,32,16]
    cx = [512,256,128,64,32,16]
    filtersu = [16,32,64,128,256,512,512]
    
    with tf.name_scope("inputs"):
        x_image = tf.reshape(x_image, [-1, 10, ry[0], cx[0], 1])
        
    
    with tf.name_scope("layer_clstm1"):
        cell1 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[0],cx[0],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[0])
    with tf.name_scope("f_rnn1"):   
        with tf.variable_scope("rnn1"):
            outputs1, state1 = tf.nn.dynamic_rnn(cell1, x_image, dtype=x_image.dtype)
            x_image1 = state1[0]   
    with tf.name_scope("f_relu1"):
        x_image1 = tf.nn.leaky_relu(x_image1,name=None,alpha = 0.15)
        '''conv1 = tf.layers.conv2d(inputs=x_image1, filters=filtersu[0], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)'''
    with tf.name_scope("f_downsample1"):
        pool1 = tf.layers.average_pooling2d(inputs=x_image1, pool_size=[poolSize, poolSize], strides=strides)
        
    with tf.name_scope("f_cnn1"):
        cnn1 = tf.layers.conv2d(inputs=pool1, filters=filtersu[0], \
                                 kernel_size=[3,3], padding='same', activation=None)
        cnn1 = tf.layers.conv2d(inputs=cnn1, filters=filtersu[1], \
                                 kernel_size=[3,3], padding='same', activation=None)
    
    with tf.name_scope('f_bnorm1'):
        f_bnorm1 = tf.layers.batch_normalization(inputs = cnn1)
        
    with tf.name_scope("f_reshape1"):
        pool11 = tf.reshape(f_bnorm1,[batchSize,1,ry[1],cx[1],filtersu[1]])
        
     
    with tf.name_scope("layer_clstm2"):
        cell2 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[1],cx[1],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[1])
        
    with tf.name_scope("f_rnn2"):  
        with tf.variable_scope("rnn2"):
            outputs2, state2 = tf.nn.dynamic_rnn(cell2, pool11, dtype=pool1.dtype)
            x_image2 = state2[0] 
            
    with tf.name_scope("f_relu2"):
        x_image2 = tf.nn.leaky_relu(x_image2,name=None,alpha = 0.15)
        '''conv2 = tf.layers.conv2d(inputs=x_image2, filters=filtersu[1], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)'''
     
    with tf.name_scope("f_downsample2"):
        pool2 = tf.layers.average_pooling2d(inputs=x_image2, pool_size=[poolSize, poolSize], strides=strides)
        
    with tf.name_scope("f_cnn2"):
        cnn2 = tf.layers.conv2d(inputs=pool2, filters=filtersu[1], \
                                 kernel_size=[3,3], padding='same', activation=None)
        cnn2 = tf.layers.conv2d(inputs=cnn2, filters=filtersu[2], \
                                 kernel_size=[3,3], padding='same', activation=tf.nn.tanh\
                                 ,kernel_initializer=tf.contrib.layers.xavier_initializer(uniform=True))
        
    with tf.name_scope('f_bnorm2'):
        f_bnorm2 = tf.layers.batch_normalization(inputs = cnn2)
        
    with tf.name_scope("f_reshape2"):
        pool12 = tf.reshape(f_bnorm2,[batchSize,1,ry[2],cx[2],filtersu[2]])
        
        
    with tf.name_scope("layer_clstm3"):
        cell3 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[2],cx[2],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[2])
    
    with tf.name_scope("f_rnn3"): 
        with tf.variable_scope("rnn3"):
            outputs3, state3 = tf.nn.dynamic_rnn(cell3, pool12, dtype=pool2.dtype)
            x_image3 = state3[0]   
            
    with tf.name_scope("f_relu3"):
        x_image3 = tf.nn.leaky_relu(x_image3,name=None,alpha = 0.15)
        
        '''conv3 = tf.layers.conv2d(inputs=x_image3, filters=filtersu[2], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)'''
        
    with tf.name_scope("f_downsample3"):
        pool3 = tf.layers.average_pooling2d(inputs=x_image3, pool_size=[poolSize, poolSize], strides=strides)
        
    
    with tf.name_scope("f_cnn3"):
        cnn3 = tf.layers.conv2d(inputs=pool3, filters=filtersu[2], \
                                 kernel_size=[3,3], padding='same', activation=None)
        cnn3 = tf.layers.conv2d(inputs=cnn3, filters=filtersu[3], \
                                 kernel_size=[3,3], padding='same', activation=None)
        
    with tf.name_scope('f_bnorm3'):
        f_bnorm3 = tf.layers.batch_normalization(inputs = cnn3)
        
    with tf.name_scope("f_reshape3"):
        pool13 = tf.reshape(f_bnorm3,[batchSize,1,ry[3],cx[3],filtersu[3]])
        
        
        
    with tf.name_scope("layer_clstm4"):
        cell4 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[3],cx[3],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[3])
        
    with tf.name_scope("f_rnn4"): 
        with tf.variable_scope("rnn4"):
            outputs4, state4 = tf.nn.dynamic_rnn(cell4, pool13, dtype=pool3.dtype)
            x_image4 = state4[0]    
            
    with tf.name_scope("f_relu4"):
        x_image4 = tf.nn.leaky_relu(x_image4,name=None,alpha = 0.15)
        '''conv4 = tf.layers.conv2d(inputs=x_image4, filters=filtersu[3], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)'''
    
    with tf.name_scope("f_downsample4"): 
        pool4 = tf.layers.average_pooling2d(inputs=x_image4, pool_size=[poolSize, poolSize], strides=strides)
        
        
    with tf.name_scope("f_cnn1"):
        cnn4 = tf.layers.conv2d(inputs=pool4, filters=filtersu[3], \
                                 kernel_size=[3,3], padding='same', activation=None)
        cnn4 = tf.layers.conv2d(inputs=cnn4, filters=filtersu[4], \
                                 kernel_size=[3,3], padding='same', activation=None)
        
    with tf.name_scope('f_bnorm4'):
        f_bnorm4 = tf.layers.batch_normalization(inputs = cnn4)
        
    
    with tf.name_scope("f_reshape4"):
        pool14 = tf.reshape(f_bnorm4,[batchSize,1,ry[4],cx[4],filtersu[4]])
        
        
        
    with tf.name_scope("layer_clstm5"):
        cell5 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[4],cx[4],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[4])
        
    with tf.name_scope("f_rnn5"): 
        with tf.variable_scope("rnn5"):
            outputs5, state5 = tf.nn.dynamic_rnn(cell5, pool14, dtype=pool14.dtype)
            x_image5 = state5[0]    
            
            
    with tf.name_scope("f_relu5"):
        x_image5 = tf.nn.leaky_relu(x_image5,name=None,alpha = 0.15)
        '''conv5 = tf.layers.conv2d(inputs=x_image5, filters=filtersu[4], \
                                 kernel_size=[kernelSize,kernelSize], padding='same', activation=tf.nn.relu)'''
        
    with tf.name_scope("f_downsample5"):
        pool5 = tf.layers.average_pooling2d(inputs=x_image5, pool_size=[poolSize, poolSize], strides=strides)
        
        
    with tf.name_scope("f_cnn5"):
        cnn5 = tf.layers.conv2d(inputs=pool5, filters=filtersu[4], \
                                 kernel_size=[3,3], padding='same', activation=None)
        cnn5 = tf.layers.conv2d(inputs=cnn5, filters=filtersu[5], \
                                 kernel_size=[3,3], padding='same', activation=None)

    with tf.name_scope('f_bnorm5'):
        f_bnorm5 = tf.layers.batch_normalization(inputs = cnn5)
        
    with tf.name_scope("r_reshape5"):
        poold5 = tf.reshape(f_bnorm5,[batchSize,1,ry[5],cx[5],filtersu[5]])
        
    with tf.name_scope("layer_dclstm5"):
        celld5 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[5],cx[5],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[5])
        
    with tf.name_scope("r_rnn5"):
        with tf.variable_scope("drnn5"):
            outputsd5, stated5 = tf.nn.dynamic_rnn(celld5, poold5, dtype=poold5.dtype)
            x_imaged5 = stated5[0]
            
    with tf.name_scope("r_relu5"):
        x_imaged5 = tf.nn.leaky_relu(x_imaged5,name=None,alpha = 0.15)
            
    with tf.name_scope('r_bnorm5'):
        r_bnorm5 = tf.layers.batch_normalization(inputs = x_imaged5)
    
    with tf.name_scope("layer_dccn4"):
        dconv4 = tf.layers.conv2d_transpose(inputs=r_bnorm5,filters=filtersu[4],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
        
        
    with tf.name_scope("r_copy4"):
        copy4 = crop_and_concat(pool4,dconv4)

    with tf.name_scope("r_reshape4"):
        poold4 = tf.reshape(copy4,[batchSize,1,ry[4],cx[4],filtersu[4]+filtersu[3]])
        
    with tf.name_scope("layer_dclstm4"):
        celld4 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[4],cx[4],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[3])
        
    with tf.name_scope("r_rnn4"):
        with tf.variable_scope("drnn4"):
            outputsd4, stated4 = tf.nn.dynamic_rnn(celld4, poold4, dtype=poold4.dtype)
            x_imaged4 = stated4[0]
            
    with tf.name_scope("r_relu4"):
        x_imaged4 = tf.nn.leaky_relu(x_imaged4,name=None,alpha = 0.15)
            
    with tf.name_scope('r_bnorm4'):
        r_bnorm4 = tf.layers.batch_normalization(inputs = x_imaged4)
     
        
        
    with tf.name_scope("layer_dccn3"):
        dconv3 = tf.layers.conv2d_transpose(inputs=r_bnorm4,filters=filtersu[3],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
        
    with tf.name_scope("r_copy3"):
        copy3 = crop_and_concat(pool3,dconv3)

    with tf.name_scope("r_reshape3"):
        poold3 = tf.reshape(copy3,[batchSize,1,ry[3],cx[3],filtersu[3]+filtersu[2]])
    
    with tf.name_scope("layer_dclstm3"):
        celld3 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[3],cx[3],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[2])
        
    with tf.name_scope("r_rnn3"):
        with tf.variable_scope("drnn3"):
            outputsd3, stated3 = tf.nn.dynamic_rnn(celld3, poold3, dtype=poold3.dtype)
            x_imaged3 = stated3[0]
    
    with tf.name_scope("r_relu3"):
        x_imaged3 = tf.nn.leaky_relu(x_imaged3,name=None,alpha = 0.15)
        
    with tf.name_scope('r_bnorm3'):
        r_bnorm3 = tf.layers.batch_normalization(inputs = x_imaged3)
     
        
        
    with tf.name_scope("layer_dccn2"):
        dconv2 = tf.layers.conv2d_transpose(inputs=r_bnorm3,filters=filtersu[2],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)
        
    with tf.name_scope("r_copy2"):
        copy2 = crop_and_concat(pool2,dconv2)
        
    with tf.name_scope("r_reshape2"):
        poold2 = tf.reshape(copy2,[batchSize,1,ry[2],cx[2],filtersu[2]+filtersu[1]])
        
    with tf.name_scope("layer_dclstm2"):
        celld2 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[2],cx[2],1], # size of input feeding into network (needed for the zero state)
                                         kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                         output_channels=filtersu[1])
        
    with tf.name_scope("r_rnn2"):
        with tf.variable_scope("drnn2"):
            outputsd2, stated2 = tf.nn.dynamic_rnn(celld2, poold2, dtype=poold2.dtype)
            x_imaged2 = stated2[0]
            
    with tf.name_scope("r_relu2"):
        x_imaged2 = tf.nn.leaky_relu(x_imaged2,name=None,alpha = 0.15) 
    
    with tf.name_scope('r_bnorm2'):
        r_bnorm2 = tf.layers.batch_normalization(inputs = x_imaged2)
       
        
        
    with tf.name_scope("layer_dccn1"):
        dconv1 = tf.layers.conv2d_transpose(inputs=r_bnorm2,filters=filtersu[1],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)

    with tf.name_scope("r_copy1"):
        copy1 = crop_and_concat(pool1,dconv1)
        
    with tf.name_scope("r_reshape1"):
        poold1 = tf.reshape(copy1,[batchSize,1,ry[1],cx[1],filtersu[1]+filtersu[0]])
        
    with tf.name_scope("layer_dclstm1"):
        celld1 = tf.contrib.rnn.Conv2DLSTMCell(input_shape=[ry[1],cx[1],1], # size of input feeding into network (needed for the zero state)
                                     kernel_shape=[kernelSize,kernelSize], # for a 3 by 3 conv
                                     output_channels=filtersu[1])
    with tf.name_scope("r_rnn1"):
        with tf.variable_scope("drnn1"):
            outputsd1, stated1 = tf.nn.dynamic_rnn(celld1, poold1, dtype=poold1.dtype)
            x_imaged1 = stated1[0]
            
    with tf.name_scope("r_relu1"):
        x_imaged1 = tf.nn.leaky_relu(x_imaged1,name=None,alpha = 0.15)
        
    with tf.name_scope('r_bnorm1'):
        r_bnorm1 = tf.layers.batch_normalization(inputs = x_imaged1)
    
    
    with tf.name_scope("layer_dccn0"):
        dconv0 = tf.layers.conv2d_transpose(inputs=r_bnorm1,filters=filtersu[1],\
            kernel_size=[kernelSize,kernelSize],strides=(2, 2),padding='same',activation=None)

    with tf.name_scope("r_relu0"):
        dconv0 = tf.nn.leaky_relu(dconv0,name=None,alpha = 0.1)
        
        
    with tf.name_scope("layer_output"):
        outl = tf.layers.conv2d(inputs=dconv0, filters=2, \
                                 kernel_size=[3,3], padding='same', activation=None)
    
    with tf.name_scope("out_softmax"):
        #out = tf.nn.softmax(outl,axis=3)
        out = tf.nn.sigmoid(outl)

    
    
    return out,tf.reduce_max(out),tf.reduce_max(f_bnorm1),tf.reduce_max(copy1)
    


def crop_and_concat(x1,x2):
    with tf.name_scope("crop_and_concat"):
        '''x1_shape = tf.shape(x1)
        x2_shape = tf.shape(x2)
        # offsets for the top left corner of the crop
        offsets = [0, (x1_shape[1] - x2_shape[1]) // 2, (x1_shape[2] - x2_shape[2]) // 2, 0]
        size = [-1, x2_shape[1], x2_shape[2], -1]
        x1_crop = tf.slice(x1, offsets, size)'''
        return tf.concat([x1, x2], 3)
    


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
    #return tl

def wce_loss(x_mask,pred):
    x_mask = tf.nn.softmax(x_mask,axis=2)
    lossv = tf.nn.weighted_cross_entropy_with_logits(
    x_mask,
    pred,
    0.7,
    name=None
    )
    return lossv


'''def tf_ssim(X, Y, K1=0.01, K2=0.03, win_size=5,
                          data_range=2.0, use_sample_covariance=True):
    X = tf.convert_to_tensor(X)
    Y = tf.convert_to_tensor(Y)

    ndim = 2  # number of spatial dimensions
    nch = tf.shape(X)[-1]

    filter_func = _with_flat_batch(tf.nn.depthwise_conv2d)
    kernel = tf.cast(tf.fill([win_size, win_size, nch, 1], 1 / win_size ** 2), X.dtype)
    filter_args = {'filter': kernel, 'strides': [1] * 4, 'padding': 'VALID'}

    NP = win_size ** ndim

    # filter has already normalized by NP
    if use_sample_covariance:
        cov_norm = NP / (NP - 1)  # sample covariance
    else:
        cov_norm = 1.0  # population covariance to match Wang et. al. 2004

    # compute means
    ux = filter_func(X, **filter_args)
    uy = filter_func(Y, **filter_args)

    # compute variances and covariances
    uxx = filter_func(X * X, **filter_args)
    uyy = filter_func(Y * Y, **filter_args)
    uxy = filter_func(X * Y, **filter_args)
    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    R = data_range
    C1 = (K1 * R) ** 2
    C2 = (K2 * R) ** 2

    A1, A2, B1, B2 = ((2 * ux * uy + C1,
                       2 * vxy + C2,
                       ux ** 2 + uy ** 2 + C1,
                       vx + vy + C2))
    D = B1 * B2
    S = (A1 * A2) / D

    #ssim = tf.reduce_mean(S, axis=[-3, -2, -1])
 
    return S'''

def _with_flat_batch(flat_batch_fn):
    def fn(x, *args, **kwargs):
        shape = tf.shape(x)
        flat_batch_x = tf.reshape(x, tf.concat([[-1], shape[-3:]], axis=0))
        flat_batch_r = flat_batch_fn(flat_batch_x, *args, **kwargs)
        r = nest.map_structure(lambda x: tf.reshape(x, tf.concat([shape[:-3], x.shape[1:]], axis=0)),
                               flat_batch_r)
        return r
    return fn



