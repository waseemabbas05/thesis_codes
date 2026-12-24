#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 14 14:18:46 2019

@author: abbas
"""
from mnist import MNIST 
import numpy as np
import tensorflow as tf
from unet_clstm_double import crnn_unet
from mnist_helper import create_summary_stack
from mnist_helper import create_mnist_seq
from helperFunctions_double_clstm import getStackAndMask
from helperFunctions_double_clstm import normalize
from helperFunctions_double_clstm import avgNeuronActStats

d_dir = '/home/wabbas/NeuronsDetection/Data/MNIST/data'
mndata = MNIST(d_dir)
mnist_data, labels = mndata.load_training()


neuronsFolders = [['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.01'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.00'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.02'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.03']]
 

networkConfig = {}
networkConfig['batchSize']=8
networkConfig['kernelSize']=3; networkConfig['seql']=5
networkConfig['poolSize']=2; networkConfig['strides']=2
networkConfig['filters'] = [16,32,64,128,256,512,512,512,512]
networkConfig['ry'] = [512,256,128,64,32]
networkConfig['cx'] = [512,256,128,64,32]
networkConfig['lossAlpha'] = 0.75
networkConfig['num_epochs'] = 5
networkConfig['num_frames'] = 2000
networkConfig['num_stacks'] = int(networkConfig['num_frames']/networkConfig['seql'])
networkConfig['num_batches'] = int(networkConfig['num_stacks']/networkConfig['batchSize'])
#networkConfig['num_batches'] = 10

params = {}
inpaintParams = {}
inpaintParams["alpha"] = 0.2
inpaintParams["beta"] = 0.5
inpaintParams["niter"] = 50
inpaintParams["step"] = 0.95
params["inpaintParams"]=inpaintParams

newDataParams = {}
newDataParams["numNewData"] = 10
newDataParams["delp"] = np.random.rand(newDataParams["numNewData"],1)/10+0.2
newDataParams["addp"] =np.random.rand(newDataParams["numNewData"],1)/10+0.2
newDataParams["dthresh"] = 15
params["newDataParams"] = newDataParams


## place holders for inputs and outputs (Inputs -1 * num_frames * W * H * 1)
## targets -1 * W * H * 3 (3 channels, foreground, background, neuron boundaries)


'''stack,mask,regions = getStackAndMask(neuronsFolders[0])
stack = normalize(stack)
stack_s=create_summary_stack(stack,10)
neuron_act,actMean,actStd = avgNeuronActStats(stack_s,regions)'''
neuron_act = np.load('neuron_act.npy')
nin = [2,7,8,10,11,12,13,14,15,16,17,19,21,22,24,26,27,28,29,32,36,37,38,39,40,45,46,48,49\
       ,64,65,66,67,68,69,72,73,74,75,76,77,87,88,89,91,92,97,99]
stack_len = 16
n_act = neuron_act[:,nin]
num_mnist = 5
batch_size = 10
mnist_batch,mnist_mask = create_mnist_seq(mnist_data,n_act,batch_size,stack_len,num_mnist)


ph_x_seq = tf.placeholder(tf.float32, [10,16,512,512]) 
ph_y_seq = tf.placeholder(tf.float32, [10,512,512,2]) 
ph_is_training = tf.placeholder(tf.bool,shape=None)
#
out = crnn_unet(ph_x_seq,ph_is_training)
                    