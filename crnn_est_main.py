#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  3 11:58:17 2019

@author: Waseem Abbas
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import time
import tkinter as tk
from tkinter import filedialog as fd
import tensorflow as tf
import json
from scipy.misc import imread
from math import sqrt
import fnmatch
import cv2 as cv
from scipy import stats

from helperFunctions import getStackAndMask
from helperFunctions import avgNeuronActStats
from helperFunctions import getProbMask
from clstm_estimator import crnn_unet
from helperFunctions import readNeuronsData
tf.reset_default_graph() 
#def main():
neuronsFolders = [['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.00'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.01'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.02'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.03']]
 


networkConfig = {}
networkConfig['batchSize']=50
networkConfig['kernelSize']=3; networkConfig['seql']=10
networkConfig['poolSize']=2; networkConfig['strides']=2
networkConfig['filters'] = [32,64,128,256,512,512,512,512]
networkConfig['ry'] = [512,256,128,64,32]
networkConfig['cx'] = [512,256,128,64,32]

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

pi= tf.placeholder(tf.float32, [50,10,512,512]) 
po= tf.placeholder(tf.float32, [50,512,512,3]) 
outf = crnn_unet(pi,po)
x_seq = np.random.rand(50,10,512,512)
y_seq = np.random.rand(50,512,512,3)
with tf.Session(config=tf.ConfigProto(device_count={'GPU': 1})) as sess:
    sess.run(tf.global_variables_initializer())
    #tf.logging.set_verbosity(tf.logging.INFO)
    out = sess.run(outf,feed_dict={pi:x_seq,po:y_seq})
    segmenter =  tf.estimator.Estimator(model_fn=crnn_unet, model_dir="./model")

    tensors_to_log = {"probabilities": "softmax_tensor"}
    logging_hook = tf.train.LoggingTensorHook(tensors=tensors_to_log, every_n_iter=50)
    
    for folderCount in range(len(neuronsFolders)):
        #for dataCounter in range(newDataParams["numNewData"]+1):
        for dataCounter in range(1):
            if dataCounter==0:
                #stack,mask,regions = getStackAndMask(neuronsFolders[folderCount])
                #stackm = getMeanStack(stack,regions) 
                #avg_neuron_act,actMean,actStd = avgNeuronActStats(stack,regions)
                #x_seq,y_seq = readNeuronsData(stack[:,:,0:2000],regions,10)
                x_seq = np.random.rand(50,10,512,512)
                y_seq = np.random.rand(50,512,512,3)
                
                train_input_fn = tf.estimator.inputs.numpy_input_fn(x={"x": x_seq},
                                                            y=y_seq,
                                                            batch_size=50,
                                                            num_epochs=None,
                                                            shuffle=True)
                segmenter.train(input_fn=train_input_fn,
                           steps=20000,
                           hooks=[logging_hook])
            else:
                avg_neuron_act,actMean,actStd = avgNeuronActStats(stack,regions)
                x_seq,y_seq = readNeuronsData(stack[:,:,0:2000],regions,10)
                train_input_fn = tf.estimator.inputs.numpy_input_fn(x={"x": x_seq},
                                                            y=y_seq,
                                                            batch_size=50,
                                                            num_epochs=None,
                                                            shuffle=True)
                segmenter.train(input_fn=train_input_fn,
                           steps=20000,
                           hooks=[logging_hook])

        


    
  

  
  
