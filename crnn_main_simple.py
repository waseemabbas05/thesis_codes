#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  3 11:58:17 2019

@author: Waseem Abbas
"""

import numpy as np
import time
import tensorflow as tf
from clstm_simple import crnn_unet
from clstm_simple import combo_loss
from helperFunctionsSimple import getStackAndMask
from helperFunctionsSimple import avgNeuronActStats
from helperFunctionsSimple import readNeuronsData
from helperFunctionsSimple import inpaintAndCompositeStack



tf.reset_default_graph() 
#def main():
neuronsFolders = [['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.00'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.01'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.02'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.03']]
 


networkConfig = {}
networkConfig['batchSize']=5
networkConfig['kernelSize']=3; networkConfig['seql']=10
networkConfig['poolSize']=2; networkConfig['strides']=2
networkConfig['filters'] = [32,64,128,256,512,512,512,512]
networkConfig['ry'] = [512,256,128,64,32]
networkConfig['cx'] = [512,256,128,64,32]
networkConfig['lossAlpha'] = 0.75
networkConfig['num_epochs'] = 10
networkConfig['num_stacks'] = int(2000/networkConfig['seql'])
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

ph_x_seq = tf.placeholder(tf.float32, [networkConfig['batchSize'],networkConfig['seql'],512,512]) 
ph_y_seq = tf.placeholder(tf.float32, [networkConfig['batchSize'],512,512,2]) 

'''x_seqf = np.random.rand(50,10,512,512)
y_seqf = np.random.rand(50,512,512,3)'''



predictions = crnn_unet(ph_x_seq)
cost = combo_loss(ph_y_seq,predictions,networkConfig['lossAlpha'])
optimizer = tf.train.AdamOptimizer().minimize(cost)



saver = tf.train.Saver()

runCheck = 0

t1 = time.time()

config = tf.ConfigProto(allow_soft_placement=False)
config.gpu_options.allow_growth = True
config.gpu_options.per_process_gpu_memory_fraction = 0.98
epoch_losses_a = np.zeros([newDataParams["numNewData"]+1,networkConfig['num_epochs']])
with tf.Session(config=config) as sess:
    writer = tf.summary.FileWriter('./graphs', sess.graph)
#with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    #tf.logging.set_verbosity(tf.logging.INFO)
    for dataCounter in range(1): 
        epoch_times = np.zeros([networkConfig['num_epochs'],1])
        for epoch in range(networkConfig['num_epochs']):
            et = time.time()
            epoch_loss = 0
            epochn = 0
            for folderCount in range(len(neuronsFolders)):
                print('Reading data')
                if dataCounter==0:
                    
                    stack,mask,regions = getStackAndMask(neuronsFolders[folderCount])
                    avg_neuron_act,actMean,actStd = avgNeuronActStats(stack,regions)
                    x_seqf,y_seqf = readNeuronsData(stack[:,:,0:2000],regions,networkConfig['seql'])
                    
                else:
                    stack,mask,regions = getStackAndMask(neuronsFolders[folderCount])
                    inpaintParams['addp']=newDataParams['addp'][dataCounter]
                    inpaintParams['delp']=newDataParams['delp'][dataCounter]
                    inpaintParams['dthresh']=newDataParams['dthresh']
                    stackn,regionsn = inpaintAndCompositeStack(stack,mask,regions,inpaintParams)
                    avg_neuron_act,actMean,actStd = avgNeuronActStats(stackn,regionsn)
                    x_seqf,y_seqf = readNeuronsData(stackn[:,:,0:2000],regionsn,networkConfig['seql'])
                ####
                print('Data read')
                for batchn in range(networkConfig['num_batches']):
                    bt = time.time()
                    epochn=epochn+1
                    in1 = batchn*networkConfig['batchSize']
                    in2 = (batchn+1)*networkConfig['batchSize']
                    x_seq = x_seqf[in1:in2,:,:,:] 
                    y_seq = y_seqf[in1:in2,:,:,:] 
                    
                    if runCheck==1:
                        saver.restore(sess, "./model/model.ckpt")
                        print("Model restored")
                        
                    _,c1 = sess.run([optimizer,cost],feed_dict={ph_x_seq:x_seq,ph_y_seq:y_seq})
                    c = np.mean(c1)
                    epoch_loss += c
                    ael =epoch_loss/(epochn)
                    
                    save_path = saver.save(sess, "./model/model.ckpt")
                    runCheck = 1
                    print("Model saved in path: %s" % save_path)
                    print('Batch processing time: '+str(time.time()-bt))
                    print('Folder: '+str(folderCount+1)+', Data: '+str(dataCounter+1))
                    print('Epoch: '+str(epoch)+'/'+str(networkConfig['num_epochs'])+\
                          ', Batch: '+str(batchn)+'/'+str(networkConfig['num_batches'])+\
                          ', Epoch loss: '+str(epoch_loss)+\
                          ', Batch loss: '+str(c)+\
                          ', Average batch loss: '+str(ael))
                print("processing finished")
            epoch_times[epoch] = time.time() - et
            epoch_losses_a[dataCounter,epoch] = epoch_loss
            
    writer.close()
            

                    
t2 = time.time()    
print('Total Elapsed time is: '+str(t2-t1))
print('Average epoch time is: '+str(np.mean(epoch_times)))


    
  

  
  
