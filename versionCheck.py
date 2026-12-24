import tensorflow as tf
import numpy as np
'''with tf.device('/gpu:0'):
    a = tf.constant([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape=[2, 3], name='a')
    b = tf.constant([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape=[3, 2], name='b')
    c = tf.matmul(a, b)
with tf.Session() as sess:
    #print (sess.run(c))'''
    
check = tf.test.is_gpu_available(
    cuda_only=False,
    min_cuda_compute_capability=None
    )
a = tf.placeholder(tf.float32,[10,1])
b = tf.placeholder(tf.float32,[10,1])
c = tf.add(a,b)

an = np.random.rand(10,1)
bn = np.random.rand(10,1)
with tf.Session() as sess:
    sess.run(tf.global_variables_initializer())
    d=sess.run(check)
    if d:
        print('gpu avaiable')
    else:
        print('gpu not available')
    print(sess.run(c,feed_dict={a:an,b:bn}))