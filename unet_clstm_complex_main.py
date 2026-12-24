#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 14 14:18:46 2019

@author: abbas
"""
import os
import time
import numpy as np
import tensorflow as tf
from unet_clstm_double import crnn_unet
from clstm_double import hinge_loss

from helper_functions_clstm import getStackAndMask
from helper_functions_clstm import normalize
#from helper_functions_clstm import avgNeuronActStats
from helper_functions_clstm import readNeuronsData
from helper_functions_clstm import sum_stack
from helper_functions_clstm import random_flips
from helper_functions_clstm import spatial_split
#from helper_functions_clstm import corr_stack
#from helper_functions_clstm import spatial_split
#from utils import IndexTracker
#from matplotlib import pyplot as plt
from inpaint_and_composite import inpaintAndCompositeStack
tf.reset_default_graph() 
#def main():

## Data folders
neuronsFolders = [['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.01.00'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.01.01'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.02.00'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.02.01']]
 
reg_folder = [['/home/wabbas/Upload/upload_100'],\
             ['/home/wabbas/Upload/upload_101']]
 

## Configuration
n_sum = 5
networkConfig = {}
networkConfig['batchSize']=4
networkConfig['kernelSize']=3; networkConfig['seql']=16
networkConfig['poolSize']=2; networkConfig['strides']=2
networkConfig['filters'] = [16,32,64,128,256,512,512,512,512]
networkConfig['ry'] = [512,256,128,64,32]
networkConfig['cx'] = [512,256,128,64,32]
networkConfig['lossAlpha'] = 0.75
networkConfig['num_epochs'] = 10
networkConfig['num_frames'] = 1920/n_sum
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
re_scale = 2
wh = int(wh/re_scale)
num_layers = 1
r_scale = 1;c_scale=1;

wh = int(wh/r_scale)

from homo_filter import apply_homo_3
filter_params = [9,5]
a=.05;b=.35;

'''fig, ax = plt.subplots(1, 1)
tracker = IndexTracker(ax, stack)

fig.canvas.mpl_connect('scroll_event', tracker.onscroll)
plt.show()'''





## place holders for inputs and outputs (Inputs -1 * num_frames * W * H * 1)
## targets -1 * W * H * 3 (3 channels, foreground, background, neuron boundaries)
ph_x_seq = tf.placeholder(tf.float32, [None,networkConfig['seql'],wh,wh]) 
if num_layers>1:
    ph_y_seq = tf.placeholder(tf.float32, [None,wh,wh,None]) 
else:
    ph_y_seq = tf.placeholder(tf.float32, [None,wh,wh])
    
ph_is_training = tf.placeholder(tf.bool,shape=None)


## place holders for inputs and outputs (Inputs -1 * num_frames * W * H * 1)
## targets -1 * W * H * 3 (3 channels, foreground, background, neuron boundaries)


batch = tf.Variable(0, dtype=tf.float32)
learning_rate = tf.train.exponential_decay(
      0.1,                # Base learning rate.
      batch * networkConfig['batchSize'],  # Current index into the dataset.
      10,          # Decay step.
      0.99,                # Decay rate.
      staircase=False)
  # Use simple momentum for the optimization.
  

update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
predictions= crnn_unet(ph_x_seq,ph_is_training)
print(predictions.shape)
#cost = combo_loss(ph_y_seq,predictions,networkConfig['lossAlpha'])

cost = hinge_loss(ph_y_seq,predictions)
with tf.control_dependencies(update_ops):
    optimizer = tf.train.AdamOptimizer(learning_rate,0.991).minimize(cost,global_step=batch)
#cost = wce_loss(ph_y_seq,predictions)
tf.summary.scalar('bloss', cost)
tf.summary.scalar('eloss', cost)
merged = tf.summary.merge_all()

if not os.path.exists('graphs_clstm'):
    os.mkdir('graphs_clstm')
graphs_folder = 'graphs_clstm'
    
if not os.path.exists('saved_clstm'):
    os.mkdir('saved_clstm')
data_folder = 'saved_clstm'
    
if not os.path.exists('model_clstm'):
    os.mkdir('model_clstm')
model_folder = 'model_clstm'

    

saver = tf.train.Saver()

runCheck = 0
networkConfig['num_batches'] = 100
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
    
    writer = tf.summary.FileWriter('./'+graphs_folder, sess.graph)
#with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    #tf.logging.set_verbosity(tf.logging.INFO)
    for dataCounter in range(1): ## number of data augmentation runs (no augmentation now)
        epoch_times = np.zeros([networkConfig['num_epochs'],1])
        for epoch in range(networkConfig['num_epochs']): #epochs
            et = time.time()
            epoch_loss = 0
            epochn = 0
            
            for folderCount in range(2):
            #for folderCount in range(len(neuronsFolders)): # one epoch iterates over all folders
                print('Reading data')
                if dataCounter==0:
                    reg_path=''.join(map(str, reg_folder[folderCount]))
                    y_seqf = np.load(os.path.join(reg_path,'FinalMasks.npy'))
                    nf = y_seqf.shape[2]*80; n_sum = 5
                    stack,mask,regions = getStackAndMask(neuronsFolders[folderCount],nf)
                    
                    stack = apply_homo_3(stack,a,b,filter_params)

                    
                    stack = sum_stack(stack,n_sum)
                    
                    stack = normalize(stack)
                    print('Data read')
                    x_seqf,y_seqf = readNeuronsData(stack,reg_path,16,0,\
                                                     num_layers,re_scale)
                    
                    #x_seqf,y_seqf = spatial_split(x_seqf,y_seqf,r_scale,c_scale)
                    
                    x_seqf,y_seqf = random_flips(x_seqf,y_seqf)
                    ## inputs and targets
                else:
                    stack,mask,regions = getStackAndMask(neuronsFolders[folderCount])
                    inpaintParams['addp']=newDataParams['addp'][dataCounter]
                    inpaintParams['delp']=newDataParams['delp'][dataCounter]
                    inpaintParams['dthresh']=newDataParams['dthresh']
                    stackn,regionsn = inpaintAndCompositeStack(stack,mask,regions,inpaintParams)
                    print('Data read')
                    x_seqf,y_seqf = readNeuronsData(stack,reg_path,16,0,\
                                                     num_layers,re_scale)
                    
                ####
                networkConfig['num_batches'] = int(x_seqf.shape[0]/networkConfig['batchSize'])
                c = 0;c1=0
                for batchn in range(networkConfig['num_batches']): # batches in one folder
                    bt = time.time()
                    epochn=epochn+1
                    in1 = batchn*networkConfig['batchSize']
                    in2 = (batchn+1)*networkConfig['batchSize']
                    x_seq = x_seqf[in1:in2,:,:,:] 
                    if num_layers>1:
                        y_seq = y_seqf[in1:in2,:,:,:] 
                    else:
                        y_seq = y_seqf[in1:in2,:,:]
                    
                    input_name = './'+data_folder+'/input_'+str(batchn+1)+'.npy'
                    target_name = './'+data_folder+'/target_'+str(batchn+1)+'.npy'
                    pred_name = './'+data_folder+'/pred_'+str(batchn+1)+'.npy'
                    
                    
                    # run the graph
                    outf= sess.run([predictions],feed_dict={ph_x_seq:x_seq,\
                                                 ph_is_training:True})
                    summary,whatever,c1 = sess.run([merged,optimizer,cost],feed_dict={ph_x_seq:x_seq,ph_y_seq:y_seq,\
                                                   ph_is_training:True})
                    
                    if (folderCount==1)&(epoch==9):
                        np.save(input_name,x_seq)
                        np.save(target_name,y_seq)
                        np.save(pred_name,outf)
                    
                    c = np.mean(c1)
                    if epoch==0:
                        batch_lossm[batchn,0]=c
                        writer.add_summary(summary, global_counter)
                    global_counter = global_counter +1
                    if global_counter%10==0:
                        saver.restore(sess, "./"+model_folder+"/model.ckpt")
                        #print("Model restored")
                    epoch_loss += c
                    
                    ael =epoch_loss/(epochn)
                    
                    save_path = saver.save(sess, "./"+model_folder+"/model.ckpt")
                    runCheck = 1
                    
                    ## just printing some results
                    if global_counter%1==0:
                        #print("Model saved in path: %s" % save_path)
                        print(sess.run(learning_rate))
                        print('............')
                        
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
