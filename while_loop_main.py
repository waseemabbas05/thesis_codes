import os
import time
import numpy as np
import tensorflow as tf
from unet_clstm_end2end import unet_end2end

ph_x= tf.placeholder(tf.float32, [256,128,128]) 
ph_xs= tf.placeholder(tf.float32, [16,128,128]) 
ph_y= tf.placeholder(tf.float32, [128,128,2]) 
temp_tensor = tf.placeholder(tf.float32,[1,128,128])
i = tf.constant(0)

x = np.random.rand(256,128,128)
xs = np.zeros([16,128,128])
y = np.random.rand(128,128,2)

ph_is_training = tf.placeholder(tf.bool,shape=None)
#pred = tf.unstack(ph_xs)
#print(pred[0].shape)
pred= unet_end2end(ph_x,ph_xs,temp_tensor,ph_is_training)
print(pred[0].shape)
'''with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    p = sess.run(pred,feed_dict={phx_x:x,ph_xs:xs,ph_is_training:True})
    print(p.shape)'''