#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 20 14:30:17 2019

@author: -
"""
#import sys
#pcheck = 'mnist' in sys.modules
#if pcheck:
#    from mnist import MNIST
#else:
#    !pip install python-mnist
import tensorflow as tf
import numpy as np
from test_layer import encoding_layer
from test_layer import decoding_layer
from test_layer import middle_layer
tf.reset_default_graph() 
ph_x_seq = tf.placeholder(tf.float32, [10,16,512,512,1]) 
ph_y_seq = tf.placeholder(tf.float32, [10,512,512,2]) 
ist = tf.placeholder(tf.bool,shape=None)

a1,b1,c1,d1=encoding_layer(ph_x_seq,8,3,2,2,ist,1)
a2,b2,c2,d2=encoding_layer(c1,16,3,2,2,ist,2)
a3,b3,c3,d3=encoding_layer(c2,32,3,2,2,ist,3)
a4,b4,c4,d4=encoding_layer(c3,64,3,2,2,ist,4)
#a5,b5,c5,d5=encoding_layer(c4,128,3,2,2,ist,5)

er= middle_layer(d4,128,3,2,2,ist)

de_r3 = decoding_layer(a4,b4,d4,er,128,3,\
                   2,2,ist,4)
de_r2 = decoding_layer(a3,b3,d3,de_r3,64,3,\
                   2,2,ist,3)
de_r1 = decoding_layer(a2,b2,d2,de_r2,32,3,\
                   2,2,ist,2)
de_r0 = decoding_layer(a1,b1,d1,de_r1,16,3,\
                   2,2,ist,1)