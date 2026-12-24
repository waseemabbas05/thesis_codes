#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  3 11:58:17 2019

@author: Waseem Abbas
"""

import numpy as np
import os
import time
import tensorflow as tf
from clstm_double_small import crnn_unet
#from clstm_double import combo_loss
#from clstm_double import focal_loss
from clstm_double import hinge_loss
from helperFunctions_double_clstm import getStackAndMask
from helperFunctions_double_clstm import normalize
from helperFunctions_double_clstm import avgNeuronActStats
from helperFunctions_double_clstm import readNeuronsData
from helperFunctions_double_clstm import inpaintAndCompositeStack



tf.reset_default_graph() 
#def main():

## Data folders
neuronsFolders = [['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.01'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.00'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.02'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.03']]
 


## Configuration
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

wh = 512
num_layers = 1

## place holders for inputs and outputs (Inputs -1 * num_frames * W * H * 1)
## targets -1 * W * H * 3 (3 channels, foreground, background, neuron boundaries)
ph_x_seq = tf.placeholder(tf.float32, [None,None,wh,wh]) 
if num_layers>1:
    ph_y_seq = tf.placeholder(tf.float32, [None,wh,wh,None]) 
else:
    ph_y_seq = tf.placeholder(tf.float32, [None,wh,wh])
    
ph_is_training = tf.placeholder(tf.bool,shape=None)



'''x_seqf = np.random.rand(50,10,512,512)
y_seqf = np.random.rand(50,512,512,3)'''


## building graph
batch = tf.Variable(0, dtype=tf.float32)
learning_rate = tf.train.exponential_decay(
      0.1,                # Base learning rate.
      batch * networkConfig['batchSize'],  # Current index into the dataset.
      10,          # Decay step.
      0.99,                # Decay rate.
      staircase=False)
  # Use simple momentum for the optimization.
  

update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
predictions,pool3m,bnormm,copy1m = crnn_unet(ph_x_seq,ph_is_training)
print(predictions.shape)
#cost = combo_loss(ph_y_seq,predictions,networkConfig['lossAlpha'])
cost = hinge_loss(ph_y_seq,predictions)
with tf.control_dependencies(update_ops):
    optimizer = tf.train.AdamOptimizer(learning_rate,0.991).minimize(cost,global_step=batch)
#cost = wce_loss(ph_y_seq,predictions)
tf.summary.scalar('bloss', cost)
tf.summary.scalar('eloss', cost)
merged = tf.summary.merge_all()

if not os.path.exists('graphs'):
    os.mkdir('graphs')

    

saver = tf.train.Saver()

runCheck = 0

epoch_lossm = np.zeros([networkConfig['num_epochs'],1])
batch_lossm = np.zeros([networkConfig['num_batches'],1])
t1 = time.time()

config = tf.ConfigProto(allow_soft_placement=True)
config.gpu_options.allocator_type ='BFC'
config.gpu_options.allow_growth = True
config.gpu_options.per_process_gpu_memory_fraction = 0.7
epoch_losses_a = np.zeros([newDataParams["numNewData"]+1,networkConfig['num_epochs']])
global_counter = 0
with tf.Session(config=config) as sess:
    writer = tf.summary.FileWriter('./graphs', sess.graph)
#with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    #tf.logging.set_verbosity(tf.logging.INFO)
    for dataCounter in range(1): ## number of data augmentation runs (no augmentation now)
        epoch_times = np.zeros([networkConfig['num_epochs'],1])
        for epoch in range(networkConfig['num_epochs']): #epochs
            et = time.time()
            epoch_loss = 0
            epochn = 0
            
            for folderCount in range(len(neuronsFolders)): # one epoch iterates over all folders
                print('Reading data')
                if dataCounter==0:
                    
                    stack,mask,regions = getStackAndMask(neuronsFolders[folderCount])
                    stack = normalize(stack)
                    print('Data read')
                    avg_neuron_act,actMean,actStd = avgNeuronActStats(stack,regions)
                    print('Stats calculated')
                    x_seqf,y_seqf = readNeuronsData(stack[:,:,0:networkConfig['num_frames']],\
                                                    regions,networkConfig['seql'],0)
                    ## inputs and targets
                else:
                    stack,mask,regions = getStackAndMask(neuronsFolders[folderCount])
                    inpaintParams['addp']=newDataParams['addp'][dataCounter]
                    inpaintParams['delp']=newDataParams['delp'][dataCounter]
                    inpaintParams['dthresh']=newDataParams['dthresh']
                    stackn,regionsn = inpaintAndCompositeStack(stack,mask,regions,inpaintParams)
                    print('Data read')
                    avg_neuron_act,actMean,actStd = avgNeuronActStats(stackn,regionsn)
                    print('Stats calculated')
                    x_seqf,y_seqf = readNeuronsData(stackn[:,:,0:networkConfig['num_frames']],\
                                                    regionsn,networkConfig['seql'],1)
                ####
                
                c = 0;c1=0
                for batchn in range(networkConfig['num_batches']): # batches in one folder
                    bt = time.time()
                    epochn=epochn+1
                    in1 = batchn*networkConfig['batchSize']
                    in2 = (batchn+1)*networkConfig['batchSize']
                    x_seq = x_seqf[in1:in2,:,:,:] 
                    y_seq = y_seqf[in1:in2,:,:,:] 
                    
                    input_name = './saved_data/input_'+str(batchn+1)+'.npy'
                    target_name = './saved_data/target_'+str(batchn+1)+'.npy'
                    pred_name = './saved_data/pred_'+str(batchn+1)+'.npy'
                    
                    
                    # run the graph
                    outf,bn5,bn1,bn0 = sess.run([predictions,pool3m,bnormm,copy1m],feed_dict={ph_x_seq:x_seq,\
                                                 ph_is_training:True})
                    summary,whatever,c1 = sess.run([merged,optimizer,cost],feed_dict={ph_x_seq:x_seq,ph_y_seq:y_seq,\
                                                   ph_is_training:True})
                    
                    if folderCount==1&epoch==0&batchn<2:
                        np.save(input_name,x_seq)
                        np.save(target_name,y_seq)
                        np.save(pred_name,outf)
                    
                    c = np.mean(c1)
                    if epoch==0:
                        batch_lossm[batchn,0]=c
                        writer.add_summary(summary, global_counter)
                    global_counter = global_counter +1
                    if global_counter%10==0:
                        saver.restore(sess, "./model/model.ckpt")
                        #print("Model restored")
                    epoch_loss += c
                    
                    ael =epoch_loss/(epochn)
                    
                    save_path = saver.save(sess, "./model/model.ckpt")
                    runCheck = 1
                    
                    ## just printing some results
                    if global_counter%1==0:
                        #print("Model saved in path: %s" % save_path)
                        print(sess.run(learning_rate))
                        print('............')
                        print('max in: '+str(np.max(x_seq))+', max forward batch norm5: '+str(bn5)+',max forward batch norm1: '\
                              +str(bn1)+', max forward batch norm0: '+str(bn0)+'max out: '+str(np.max(outf)))
                        print('. . . . . . . . . . . . . . .')
                        print('Batch processing time: '+str(time.time()-bt))
                        bt = time.time()
                        print('Folder: '+str(folderCount+1)+', Data: '+str(dataCounter+1))
                        print('Epoch: '+str(epoch)+'/'+str(networkConfig['num_epochs'])+\
                              ', Batch: '+str(batchn)+'/'+str(networkConfig['num_batches'])+\
                              ', Epoch loss: '+str(epoch_loss)+\
                              ', Batch loss: '+str(c)+\
                              ', Average batch loss: '+str(ael))
                print("processing finished")
                #summ = sess.run(performance_summaries, feed_dict={ph_eloss:ael, ph_bloss:batch_lossm})
                #writer.add_summary(summ, epoch)
                epoch_lossm[epoch,0]=ael
            epoch_times[epoch] = time.time() - et
            epoch_losses_a[dataCounter,epoch] = epoch_loss
            
            
    writer.close()
            

                    
t2 = time.time()    
print('Total Elapsed time is: '+str(t2-t1))
print('Average epoch time is: '+str(np.mean(epoch_times)))


    
  

  
  
