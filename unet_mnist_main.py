#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 14 14:18:46 2019
####
@author: abbas
"""
import os
import time
import math
from mnist import MNIST 
import numpy as np
import tensorflow as tf
from unet_clstm_double import crnn_unet
from mnist_helper import create_mnist_seq
from clstm_double import hinge_loss
#from losses import dice_cost as loss
from losses import wce_loss as loss

d_dir = '/home/wabbas/NeuronsDetection/Data/MNIST/data'
mndata = MNIST(d_dir)
mnist_data, labels = mndata.load_training()


neuronsFolders = [['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.01'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.00'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.02'],\
             ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.00.03']]
 

networkConfig = {}
networkConfig['batchSize']=int(10)
networkConfig['kernelSize']=3; networkConfig['seql']=16
networkConfig['poolSize']=2; networkConfig['strides']=2
networkConfig['filters'] = [16,32,64,128,256,512,512,512,512]
networkConfig['ry'] = [512,256,128,64,32]
networkConfig['cx'] = [512,256,128,64,32]
networkConfig['lossAlpha'] = 0.75
networkConfig['num_epochs'] = 10
networkConfig['num_frames'] = 2000
networkConfig['num_stacks'] = int(networkConfig['num_frames']/networkConfig['seql'])
networkConfig['num_stacks'] = 200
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
newDataParams["numNewData"] = 5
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
n_act = neuron_act
num_mnist = 5
data_size = 500
num_l = 2

N = 28*(2*num_mnist+1)
bN = bin(N)
N = int(math.pow(2,len(bN)-4))
print(N)
    
ph_x_seq = tf.placeholder(tf.float32, [networkConfig['batchSize'],16,N,N]) 
if num_l==1:
    ph_y_seq = tf.placeholder(tf.float32, [networkConfig['batchSize'],N,N]) 
else:
    ph_y_seq = tf.placeholder(tf.float32, [networkConfig['batchSize'],N,N,2]) 
ph_is_training = tf.placeholder(tf.bool,shape=None)
#

                    

batch = tf.Variable(0, dtype=tf.float32)
learning_rate = tf.train.exponential_decay(
      0.98,                # Base learning rate.
      batch * networkConfig['batchSize'],  # Current index into the dataset.
      10,          # Decay step.
      0.99,                # Decay rate.
      staircase=False)
  # Use simple momentum for the optimization.
  

update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
predictions = crnn_unet(ph_x_seq,ph_is_training)
print(predictions.shape)
print(ph_y_seq.shape)
#cost = combo_loss(ph_y_seq,predictions,networkConfig['lossAlpha'])
cost = loss(ph_y_seq,predictions)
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

config=tf.ConfigProto(log_device_placement=True)
config.gpu_options.allow_growth = True
#config.gpu_options.allocator_type ='BFC'
config.gpu_options.allow_growth = True
config.gpu_options.per_process_gpu_memory_fraction = 0.8
newDataParams["numNewData"] = 5
epoch_losses_a = np.zeros([newDataParams["numNewData"]+1,networkConfig['num_epochs']])
global_counter = 0
with tf.Session(config=config) as sess:
    writer = tf.summary.FileWriter('./graphs', sess.graph)
#with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    #tf.logging.set_verbosity(tf.logging.INFO)
    for data_counter in range(newDataParams["numNewData"]):
        x_seqf,y_seqf = create_mnist_seq(mnist_data,n_act,data_size,stack_len,num_mnist\
                                         ,num_l)
        print(x_seqf.shape)
        epoch_times = np.zeros([networkConfig['num_epochs'],1])
        for epoch in range(networkConfig['num_epochs']): #epochs
            et = time.time()
            epoch_loss = 0
            epochn = 0
            
            for batchn in range(networkConfig['num_batches']): # batches in one folder
                bt = time.time()
                epochn=epochn+1
                in1 = batchn*networkConfig['batchSize']
                in2 = (batchn+1)*networkConfig['batchSize']
                x_seq = x_seqf[in1:in2,:,:,:] 
                y_seq = y_seqf[in1:in2,:,:] 
                
                input_name = './saved_data/input_'+str(epoch+1)+'_'+str(data_counter)+'.npy'
                target_name = './saved_data/target_'+str(epoch+1)+'_'+str(data_counter)+'.npy'
                pred_name = './saved_data/pred_'+str(epoch+1)+'_'+str(data_counter)+'.npy'
                
                
                # run the graph
                outf = sess.run([predictions],feed_dict={ph_x_seq:x_seq,\
                                             ph_is_training:True})
                c1 = sess.run([optimizer,cost],feed_dict={ph_x_seq:x_seq,ph_y_seq:y_seq,\
                                               ph_is_training:True})
                #
                if (batchn==0):
                    np.save(input_name,x_seq)
                    np.save(target_name,y_seq)
                    np.save(pred_name,outf)
                
                c = c1[1]
                if (epoch==networkConfig['num_epochs'])&(batchn==0):
                    summary=sess.run(merged,feed_dict={ph_x_seq:x_seq,ph_y_seq:y_seq,\
                                               ph_is_training:True})
                    writer.add_summary(summary, epoch)
                    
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
                    print('Batch processing time: '+str(time.time()-bt))
                    bt = time.time()
                    print('Data: '+str(data_counter+1))
                    print('Epoch: '+str(epoch)+'/'+str(networkConfig['num_epochs'])+\
                          ', Batch: '+str(batchn)+'/'+str(networkConfig['num_batches'])+\
                          ', Epoch loss: '+str(epoch_loss)+\
                          ', Batch loss: '+str(c)+\
                          ', Average batch loss: '+str(ael))
            
            
            
            
        print("processing finished")

        epoch_times[epoch] = time.time() - et
        epoch_losses_a[data_counter,epoch] = epoch_loss
            
            
    writer.close()
            

                    
t2 = time.time()    
print('Total Elapsed time is: '+str(t2-t1))
print('Average epoch time is: '+str(np.mean(epoch_times)))
