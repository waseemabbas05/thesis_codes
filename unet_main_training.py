import os
import time
import numpy as np
import tensorflow as tf

from unet_clstm_double import crnn_unet
from losses import wce_loss as loss
from helpers_clstm_augment import getStackAndMask
from helpers_clstm_augment import augmentData

tf.reset_default_graph() 
#def main():

## Data folders
neuronsFolders = ['/home/wabbas/NeuronsDetection/Data/Supervised/Training/neurofinder.01.00'] # path to neurofinder folder
# which has 'images' and 'regions' subdirectories. If using any other data source, put it in a subfolder named 'images' and then direct this to main folder containing 'images' subfolder
 
regions_folder = ['/home/wabbas/Upload/upload_100/manual'] ## folder containing ground truth json file
 

## Configuration
networkConfig = {}
networkConfig['batchSize']=16;
networkConfig['seql']=16
networkConfig['num_frames'] = 2250/5
networkConfig['num_batches'] = 100
networkConfig['num_epochs'] = 100


wh = int(128)


filter_params = [9,5]


a=.05;b=.35;
num_layers = 2
ph_x_seq = tf.placeholder(tf.float32, [None,networkConfig['seql'],wh,wh]) 
if num_layers>1:
    ph_y_seq = tf.placeholder(tf.float32, [None,wh,wh,num_layers]) 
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

cost = loss(ph_y_seq,predictions)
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

t1 = time.time()

config = tf.ConfigProto(allow_soft_placement=True)
config.gpu_options.allocator_type ='BFC'
config.gpu_options.allow_growth = True
config.gpu_options.per_process_gpu_memory_fraction = 0.7
global_counter = 0

print('Reading data')
reg_path=''.join(map(str, regions_folder[0]))
stack = getStackAndMask(neuronsFolders[0],-1,5,filter_params)

regions_folder= '/home/wabbas/Upload/upload_100/manual'
regions_file = os.path.join(regions_folder,'coords.json')
st_file = os.path.join(regions_folder,'spike_times.npy') ## manually tracked spike times for each neuron. This will be removed
# in future versions completely
mm_file = os.path.join(regions_folder,'Manual_Masks.npy') ## manual masks active at each temporal window (currently manual
# masks are computed for each 80 frames window)
spike_times = np.load(st_file)
manual_masks = np.load(mm_file)

import json
with open(regions_file) as json_file:  
    regions = json.load(json_file)
    
x_seqf,y_seqf = augmentData(stack,regions,spike_times,16,-1,num_layers)
networkConfig['num_batches'] = int(x_seqf.shape[0]/networkConfig['batchSize'])
batch_lossm = np.zeros([networkConfig['num_batches'],1])

with tf.Session(config=config) as sess:
    
    writer = tf.summary.FileWriter('./'+graphs_folder, sess.graph)
#with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    epoch_times = np.zeros([networkConfig['num_epochs'],1])
    for epoch in range(networkConfig['num_epochs']): #epochs
        et = time.time()
        epoch_loss = 0
        epochn = 0
        
        print('Data read')
        batchsaven = round((networkConfig['num_batches']-1)*np.random.rand())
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

            input_name = './saved_clstm/input_'+str(epoch+1)+'.npy'
            target_name = './saved_clstm/target_'+str(epoch+1)+'.npy'
            pred_name = './saved_clstm/pred_'+str(epoch+1)+'.npy'


            # run the graph
            outf= sess.run([predictions],feed_dict={ph_x_seq:x_seq,\
                                         ph_is_training:True})
            summary,whatever,c1 = sess.run([merged,optimizer,cost],feed_dict={ph_x_seq:x_seq,ph_y_seq:y_seq,\
                                           ph_is_training:True})

            if batchn==batchsaven:
                np.save(target_name,y_seq)
                np.save(pred_name,outf)
            if (epoch==5)&(batchn==4):
                np.save(input_name,x_seq)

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
                print('Epoch: '+str(epoch)+'/'+str(networkConfig['num_epochs'])+\
                      ', Batch: '+str(batchn)+'/'+str(networkConfig['num_batches'])+\
                      ', Epoch loss: '+str(epoch_loss)+\
                      ', Batch loss: '+str(c)+\
                      ', Average batch loss: '+str(ael))
        print("processing finished")
