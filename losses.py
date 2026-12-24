import keras.backend as K
import numpy as np
import tensorflow as tf

def tversky(y_true, y_pred):
    y_true_pos = tf.to_float(y_true)
    y_pred_pos = tf.to_float(y_pred)
    smooth = 0.001
    #y_true_pos = tf.layers.Flatten()(y_true_pos)
    #y_pred_pos = tf.layers.Flatten()(y_pred_pos)
    
    #y_true_pos = y_true
    #y_pred_pos = y_pred
    '''true_pos = tf.math.reduce_sum(tf.math.multiply(y_true_pos , y_pred_pos),1)
    false_neg = tf.math.reduce_sum(tf.math.multiply(y_true_pos , (1-y_pred_pos)),1)
    false_pos = tf.math.reduce_sum(tf.math.multiply((1-y_true_pos),y_pred_pos),1)'''
    true_pos = tf.reduce_sum(tf.multiply(y_true_pos , y_pred_pos),[1,2,3])
    false_neg = tf.reduce_sum(tf.multiply(y_true_pos , (1-y_pred_pos)),[1,2,3])
    false_pos = tf.reduce_sum(tf.multiply((1-y_true_pos),y_pred_pos),[1,2,3])
    true_neg = tf.reduce_sum(tf.multiply((1-y_true_pos),(1-y_pred_pos)),[1,2,3])
    alpha = 0.0003
    tvloss = (true_pos +smooth)/(true_pos + alpha*false_neg + (1-alpha)*false_pos + smooth)
    return tf.reduce_mean(tvloss),true_pos,true_neg,false_pos,false_neg
    #return tvloss

def tversky_loss(y_truei, y_predi):
    y_true = tf.one_hot(tf.argmax(y_truei,axis=3),axis=3,on_value=1,off_value=0,depth=3)
    y_pred = tf.one_hot(tf.argmax(y_predi,axis=3),axis=3,on_value=1,off_value=0,depth=3)
    #y_true = tf.cast(y_true + 0.3, tf.int32)
    #y_pred = tf.cast(y_pred + 0.3, tf.int32)
    tvloss,true_pos,true_neg,false_pos,false_neg = tversky(y_true,y_pred)
    return 1-tvloss,true_pos,true_neg,false_pos,false_neg

def ssim_loss(img1,img2):
    img1 = tf.to_float(img1)
    img2 = tf.to_float(img2)
    ssimv=tf.image.ssim(img1,img2,max_val=1.0)
    ssimv = tf.divide(tf.add(ssimv,1),2)
    ssimvr = tf.subtract(1.0,ssimv)
    #return 1-ssimvr
    return 1-tf.reduce_mean(ssimvr)

def combo_loss(x_mask,pred,alpha):
    x_mask = tf.to_float(x_mask)
    pred = tf.to_float(pred)
    tl,_,_,_,_=tversky_loss(x_mask, pred)
    return (1-alpha)*ssim_loss(x_mask,pred)+(alpha)*tl
    return ssim_loss(x_mask,pred)

def wce_loss(x_mask,pred):
    labels = tf.nn.softmax(x_mask,axis=2)
    logits = tf.nn.softmax(pred,axis=2)
    lossv = tf.nn.softmax_cross_entropy_with_logits(
    labels=labels,
    logits=logits,
    name=None
    )
    '''lossv = tf.nn.softmax_cross_entropy_with_logits(
    _sentinel=None,
    labels=x_mask,
    logits=pred,
    dim=-1,
    name=None,
    axis=None
    )
    lossv = tf.losses.sparse_softmax_cross_entropy(
    labels,
    logits,
    weights=1.0,
    scope=None,
    loss_collection=tf.GraphKeys.LOSSES,
    reduction=None
    )'''
    return tf.reduce_mean(lossv)
    
from keras.losses import mean_squared_error
M_tree_5 = np.array([[0., 1., 1., 1., 1.],
                   [1., 0., 0.6, 0.2, 0.5],
                   [1., 0.6, 0., 0.6, 0.7],
                   [1., 0.2, 0.6, 0., 0.5],
                   [1., 0.5, 0.7, 0.5, 0.]], dtype=np.float64)

M_tree_4 = np.array([[0., 1., 1., 1.,],
                     [1., 0., 0.6, 0.5],
                     [1., 0.6, 0., 0.7],
                     [1., 0.5, 0.7, 0.]], dtype=np.float64)

def dice_cost(y_true, y_predicted):

    num_sum = 2.0 * K.sum(y_true * y_predicted) + K.epsilon()
    den_sum = K.sum(y_true) + K.sum(y_predicted)+ K.epsilon()

    return num_sum/den_sum


def categorical_crossentropy_3d_lambda(y_true,y_pred):

    y_true_flatten = K.flatten(y_true)
    y_pred_flatten = K.flatten(y_pred)
    y_pred_flatten_log = -K.log(y_pred_flatten + K.epsilon())

    # cross_entropy = K.dot(y_true_flatten, K.transpose(y_pred_flatten_log))
    cross_entropy = tf.reduce_sum(tf.multiply(y_true_flatten, y_pred_flatten_log))
    mean_cross_entropy = cross_entropy / (K.sum(y_true) + K.epsilon())
    return mean_cross_entropy


def wasserstein_disagreement_map(prediction, ground_truth, M):
    """
    Function to calculate the pixel-wise Wasserstein distance between the
    flattened pred_proba and the flattened labels (ground_truth) with respect
    to the distance matrix on the label space M.
    :param prediction: the logits after softmax
    :param ground_truth: segmentation ground_truth
    :param M: distance matrix on the label space
    :return: the pixelwise distance map (wass_dis_map)
    """
    # pixel-wise Wassertein distance (W) between flat_pred_proba and flat_labels
    # wrt the distance matrix on the label space M
    n_classes = K.int_shape(prediction)[-1]
    # unstack_labels = tf.unstack(ground_truth, axis=-1)
    ground_truth = tf.cast(ground_truth, dtype=tf.float64)
    # unstack_pred = tf.unstack(prediction, axis=-1)
    prediction = tf.cast(prediction, dtype=tf.float64)
    # print("shape of M", M.shape, "unstacked labels", unstack_labels,
    #       "unstacked pred" ,unstack_pred)
    # W is a weighting sum of all pairwise correlations (pred_ci x labels_cj)
    pairwise_correlations = []
    for i in range(n_classes):
        for j in range(n_classes):
            pairwise_correlations.append(
                M[i, j] * tf.multiply(prediction[:,i], ground_truth[:,j]))
    wass_dis_map = tf.add_n(pairwise_correlations)
    return wass_dis_map


def generalised_wasserstein_dice_loss(y_true, y_predicted ):


    """
    Function to calculate the Generalised Wasserstein Dice Loss defined in
    Fidon, L. et. al. (2017) Generalised Wasserstein Dice Score for Imbalanced
    Multi-class Segmentation using Holistic Convolutional Networks.
    MICCAI 2017 (BrainLes)
    :param prediction: the logits (before softmax)
    :param ground_truth: the segmentation ground_truth
    :param weight_map:
    :return: the loss
    """
    # apply softmax to pred scores
    n_classes = K.int_shape(y_predicted)[-1]


    ground_truth = tf.cast(tf.reshape(y_true,(-1,n_classes)), dtype=tf.int64)
    pred_proba = tf.cast(tf.reshape(y_predicted,(-1,n_classes)), dtype=tf.float64)

    # M = tf.cast(M, dtype=tf.float64)
    # compute disagreement map (delta)
    M = M_tree_4
    # print("M shape is ", M.shape, pred_proba, one_hot)
    delta = wasserstein_disagreement_map(pred_proba, ground_truth, M)
    # compute generalisation of all error for multi-class seg
    all_error = tf.reduce_sum(delta)
    # compute generalisation of true positives for multi-class seg
    one_hot = tf.cast(ground_truth, dtype=tf.float64)
    true_pos = tf.reduce_sum(
        tf.multiply(tf.constant(M[0, :n_classes], dtype=tf.float64), one_hot),
        axis=1)
    true_pos = tf.reduce_sum(tf.multiply(true_pos, 1. - delta), axis=0)
    WGDL = 1. - (2. * true_pos) / (2. * true_pos + all_error)

    return tf.cast(WGDL, dtype=tf.float32)

def generalized_dice_loss(labels, logits):
    #labels = tf.cast(labels, dtype=tf.int32)
    
    smooth = 1e-17
    shape = tf.TensorShape(logits.shape).as_list()
    depth = int(shape[-1])
    #labels = tf.one_hot(labels, depth, dtype=tf.float32)
    labels = tf.nn.softmax(labels)
    logits = tf.nn.softmax(logits)
    weights = 1.0 / (tf.reduce_sum(labels, axis=[0, 1, 2])**2)
    print(labels.shape)
    numerator = tf.reduce_sum(labels * logits, axis=[0, 1, 2])
    numerator = tf.reduce_sum(weights * numerator)

    denominator = tf.reduce_sum(labels + logits, axis=[0, 1, 2])
    denominator = tf.reduce_sum(weights * denominator)

    loss = 1.0 - 2.0*(numerator + smooth)/(denominator + smooth)
    return loss


def _with_flat_batch(flat_batch_fn):
    def fn(x, *args, **kwargs):
        shape = tf.shape(x)
        flat_batch_x = tf.reshape(x, tf.concat([[-1], shape[-3:]], axis=0))
        flat_batch_r = flat_batch_fn(flat_batch_x, *args, **kwargs)
        r = nest.map_structure(lambda x: tf.reshape(x, tf.concat([shape[:-3], x.shape[1:]], axis=0)),
                               flat_batch_r)
        return r
    return fn



def focal_loss(targets,y_pred):
    alpha=0.25; gamma=2
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1 - tf.keras.backend.epsilon())
    logits = tf.log(y_pred / (1 - y_pred))
    weight_a = alpha * (1 - y_pred) ** gamma * targets
    weight_b = (1 - alpha) * y_pred ** gamma * (1 - targets)
    
    loss =  (tf.log1p(tf.exp(-tf.abs(logits))) + tf.nn.relu(-logits)) * (weight_a + weight_b) + logits * weight_b 
    return tf.reduce_mean(loss)

def hinge_loss(targets,y_pred):
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1 - tf.keras.backend.epsilon())
    logits = logits = tf.log(y_pred / (1 - y_pred))
    hloss=tf.losses.hinge_loss(
    targets,
    logits,
    weights=1.0
    )
    return tf.reduce_mean(hloss)