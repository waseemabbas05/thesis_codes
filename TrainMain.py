#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan  1 10:38:25 2019

@author: -
"""
import tensorflow as tf
import numpy as np
import datetime
import os
with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        saver = tf.train.Saver()


        modelSavePath = "/home/wabbas/Prototype/Data/Models/CNN3D/cnnModel.ckpt"
        modelRestorePath = "/home/wabbas/Prototype/Data/Models/CNN3D/"
        totalFolders = len(Folders[0])
        imNum = 0
        imgBatchSize = 5
        statesList = list()
        for fi in range(totalFolders):
            videoFolders = Folders[0]
            imagesFolder = ''.join(map(str, videoFolders[fi]))
            imagesList = os.listdir(imagesFolder);
            totalImages = len(imagesList)
            imgFolderIters = int(totalImages/imgBatchSize) + 1
            config['fi'] = fi
            for imgBatchCount in range(imgFolderIters):
                config['imgBatchCount'] = imgBatchCount
                from helperFunctions import createDataset
                Inputs,Targets,imNum,statesList = createDataset(config,Folders,fi,imNum,\
                                                               imgBatchSize,statesList)


                if len(Inputs.shape)>2:
                    from helperFunctions import trainAndTestData
                    x_train_data,y_train_data,x_test_data,y_test_data = trainAndTestData\
                    (config,Inputs,Targets)
                    del Inputs,Targets
                    # run epochs
                    for epoch in range(epochs):
                        start_time_epoch = datetime.datetime.now()
                        
                        epoch_loss = 0
                        if(len(os.listdir(modelRestorePath))>0):
                            saver.restore(sess, modelSavePath)
                            print('Model restored from: ' + modelRestorePath)
                        # mini batch
                        #for itr in range(iterations):
                        print('Epoch '+ str(epoch) + ' started for image batch: ' + \
                          str(imgBatchCount+1) +\
                          ' folder number: ' +  str(fi+1))
#                        mini_batch_x = x_train_data[itr*batch_size: (itr+1)*batch_size]
                        mini_batch_x = x_train_data
                        #print(mini_batch_x.shape)
                        #print(batch_size)
#                        mini_batch_y = y_train_data[itr*batch_size: (itr+1)*batch_size]
                        mini_batch_y = y_train_data
                        #print(sess.run(cost,feed_dict={x_input: mini_batch_x, y_input: mini_batch_y}))
                            
                        #mini_batch_x  = x_train_data; mini_batch_y = y_train_data
                        _optimizer, _cost = sess.run([optimizer, cost], feed_dict={x_input: mini_batch_x, y_input: mini_batch_y})
                        epoch_loss = _cost
        #                            p = sess.run(prediction,feed_dict = {x_input: mini_batch_x})
        #                            pl = np.concatenate((p,mini_batch_y),axis=1)
        #                            print(pl)
                        print(sess.run(cost,feed_dict={x_input: mini_batch_x, y_input: mini_batch_y}))
            
                        #  using mini batch in case not enough memory
                        acc = 0
                        itrs = int(len(x_test_data)/batch_size) + 1
                        #for itr in range(itrs):
#                        mini_batch_x_test = x_test_data[itr*batch_size: (itr+1)*batch_size]
                        mini_batch_x_test = x_test_data
                        mini_batch_y_test = y_test_data
                        acc = sess.run(accuracy, feed_dict={x_input: mini_batch_x_test, y_input: mini_batch_y_test})
                        
                        
                        end_time_epoch = datetime.datetime.now()
                        save_path = saver.save(sess, modelSavePath)
                        print("Model saved in path: %s" % save_path)
                        print(' Testing Set Accuracy:'+ str(acc/itrs) + ' Time elapse: '+ str(end_time_epoch - start_time_epoch))
                    pred=sess.run(prediction, feed_dict={x_input: x_test_data})
                    pred1 = np.concatenate((y_test_data,pred),axis=1)
                    np.set_printoptions(threshold=np.inf)
                    print(pred1)  
#        if (imgBatchCount==10)&(fi==0):
#            statesList1=list();imNum1=0
#            from helperFunctions import createDatasetSingle
#            from helperFunctions import labels2Images
#            imagesFolder = ''.join(map(str, foldersTest[0]))
#            imagesList1 = os.listdir(imagesFolder);
#            totalImages1 = len(imagesList1)
#            for imn in range(totalImages1):
#                Inputs1,imNum1,statesList1 = createDatasetSingle(foldersTest,imNum1,statesList1)
#                if Inputs1.shape[0]>1:
#                    predy = sess.run(prediction, feed_dict={x_input: Inputs1})
#                    labels2Images(foldersTest,statesList1,imNum1,predy)
#                    
#        if (imgBatchCount==50)&(fi==1):
#            wf= '/home/wabbas/Prototype/Data/WrittenFrames/PS3_Vid10_1/'
#            foldersTest[2]=wf
#            statesList1=list();imNum1=0
#            from helperFunctions import createDatasetSingle
#            from helperFunctions import labels2Images
#            imagesFolder = ''.join(map(str, foldersTest[0]))
#            imagesList1 = os.listdir(imagesFolder);
#            totalImages1 = len(imagesList1)
#            for imn in range(totalImages1):
#                Inputs1,imNum1,statesList1 = createDatasetSingle(foldersTest,imNum1,statesList1)
#                if Inputs1.shape[0]>1:
#                    predy = sess.run(prediction, feed_dict={x_input: Inputs1})
#                    labels2Images(foldersTest,statesList1,imNum1,predy)
                                #predy = sess.run(prediction, feed_dict={x_input: Inputs})
                                #print(predy)
                            
#                        end_time = datetime.datetime.now()
#                    print('Time elapse: '+  str(end_time - start_time))
            #return(prediction,cost,accuracy)
#                        a=np.load('tempAcc.npy')
#                        a=np.append(a,acc/itrs,axis=None)
#                        np.save('tempAcc.npy',a)
            
