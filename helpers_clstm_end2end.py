# -*- coding: utf-8 -*-
"""
A collection of utility functions
"""
from PIL import Image
import os,json,fnmatch
import numpy as np
from summary_images import local_correlations_fft
from homo_filter import apply_homo_3
import cv2


def normalize(x):
    x = x.astype(np.float32)
    return (x-np.min(x))/(np.max(x)-np.min(x))
def sum_stack(stack,n,no):
    stacks = stack.shape
    nn = int(round((stacks[2]-no)/(n-no))-1)
    stackn = np.zeros([stacks[0],stacks[1],nn])
    in1 = 0; in2 = n
    for i in range(nn):
        stackn[:,:,i] = np.mean(stack[:,:,in1:in2],axis=2)
        in1 = in2 - no; in2 = in1 + n        
    return stackn


def getStackAndMask(*argv):
    assert len(argv)>0
    folder = argv[0]
    
    '''
    This is a custom built function for reading neuronal stacks and their corresponding
    neuronal masks. The function assumes that calcium imaging data slice will be
    stored in .tiff format in a folder named "images" and the neuronal coordinates are
    sored in a json file in another folder named "regions". Both the regions and images
    folders should be located in the folder this function receives as input
    
    Inputs: 
        folder: Complete path of the folder which contains images and regions sub folders
        
    Outputs: 
        imgStack: image stack for all the calcium imaging slices
        regions: a python list for coordiantes of every neuron
        mask: binary mask for neurons
    '''
    file = 'image00000.tiff'
    if type(folder) is list:
        path=''.join(map(str, folder))
    else:
        path=folder
    img_path = os.path.join(path,'images', file)
    if len(argv)>1:
        num_read = argv[1]
        if num_read>0:
            imgStack = readtiff(img_path,num_read)
        else:
            imgStack = readtiff(img_path)
    
    if len(argv)>2:
        n_sum = argv[2]
        n_overlap = argv[3]
        imgStack = sum_stack(imgStack,n_sum,n_overlap)
        imgStack = normalize(imgStack)
    if len(argv)>3:
        filter_params = argv[4]
        a=.05;b=.35;
        imgStack = apply_homo_3(imgStack,a,b,filter_params)
    return imgStack



def readtiff(*argv):
    assert len(argv)>0
    file_path = argv[0]
    if(file_path==1):
        1
        #path,file=browsefile()
        #file_path = os.path.join(path, file)
    else:
        path, file = os.path.split(file_path)
        
    if(file.endswith('.tiff')):
        extstr = '*.tiff'
        ext = '.tiff'
    elif(file.endswith('.tif')):
        extstr = '*.tif'
        ext = '.tiff'
    numfiles = len(fnmatch.filter(os.listdir(path), extstr))
    if(numfiles==1):
        im = np.array(Image.open(file_path))
        #im = normalize(im)
    elif(numfiles>1):
        im0 = np.array(Image.open(file_path))
        
        r,c=im0.shape
        if len(argv)==1:
            numfiles = numfiles
        else:
            numfiles = argv[1]
        im = np.zeros([r,c,numfiles])
            
        for i in range (numfiles):
            
            lrem = 5 - len(str(i))
            zrem = '0'
            for j in range(lrem-1):
                zrem = zrem + str(0)
            fname = 'image'+zrem+str(i)+ext
            file_path = os.path.join(path, fname)
            imt = np.array(Image.open(file_path))
            #imt = normalize(imt)
            im[:,:,i] = imt
            if i%50==0:
                print('frame number: '+str(i)+', name: '+fname+' being read')
        
        
    else:
        im = []
    return(im)


def readJSON(path,dims):    
    folderpath = os.path.dirname(path)
    jsonfile = os.path.join(folderpath, 'regions','regions.json')
    with open(jsonfile) as f:
        regions = json.load(f)
    
    return regions
           
    
def random_flips(x_seqf,y_seqf):
    bn,seql,w,h = x_seqf.shape
    
    x_seqn = np.zeros([bn*4,seql,w,h])
    y_seqn = np.zeros([bn*4,w,h])
    
    x_seqn[0:bn,:,:,:] = x_seqf
    y_seqn[0:bn,:,:] = y_seqf
    for i in range(bn):
        mask_flip = np.flipud(y_seqf[i,:,:])
        y_seqn[bn+i:,:] = mask_flip
        for j in range(seql):
            frame_flip = np.flipud(x_seqf[i,j,:,:])
            x_seqn[bn+i,j,:,:] = frame_flip
            
    for i in range(bn):
        mask_flip = np.flipud(y_seqf[i,:,:])
        mask_flip = np.fliplr(mask_flip)
        y_seqn[2*bn+i:,:] = mask_flip
        for j in range(seql):
            frame_flip = np.flipud(x_seqf[i,j,:,:])
            frame_flip = np.fliplr(frame_flip)
            x_seqn[2*bn+i,j,:,:] = frame_flip
            
    for i in range(bn):
        mask_flip = np.fliplr(y_seqf[i,:,:])
        y_seqn[3*bn+i:,:] = mask_flip
        for j in range(seql):
            frame_flip = np.fliplr(x_seqf[i,j,:,:])
            x_seqn[3*bn+i,j,:,:] = frame_flip
    
    indr = np.random.permutation(bn*4)
    x_seqn = x_seqn[indr,:,:,:]
    y_seqn = y_seqn[indr,:,:]
    return x_seqn,y_seqn

    
    
def overlap_mask(regions,dim):
    kernel = np.ones((2,2), np.uint8)
    num_neurons = len(regions)
    num_layers = 3
    mask = np.zeros([dim,dim,num_layers])
    activei = np.zeros([num_neurons,2])
    activej = np.zeros([num_neurons,2])
    activek = np.zeros([num_neurons,2])
    activeijk = np.zeros([num_neurons,2])
    ti =0; tj = 0; tk = 0; tijk = 0;
    for i in range(num_neurons):
        coordsi = np.array(regions[i]["regions"]["coordinates"])-1
        maski = np.zeros([dim,dim])
        maski[coordsi[:,0],coordsi[:,1]]=1
        overlapi = np.sum(maski*mask[:,:,0])/coordsi.shape[0]
        overlapj = np.sum(maski*mask[:,:,1])/coordsi.shape[0]
        overlapk = np.sum(maski*mask[:,:,2])/coordsi.shape[0]
        if i%50==0:
            print('evaluating neruon: '+str(i))
        
        if overlapi==0:
            activei[i,0] = 1
            ti = ti+1
            mask[coordsi[:,0],coordsi[:,1],0]=1
        elif (overlapi!=0)&(overlapj==0):
            activej[i,0] = 1
            tj = tj+1
            mask[coordsi[:,0],coordsi[:,1],1]=1
        elif (overlapi!=0)&(overlapj!=0)&(overlapk==0):
            activek[i,0] = 1
            tk = tk+1
            mask[coordsi[:,0],coordsi[:,1],2]=1
        else:
            tijk = tijk+1
            overlap_matrix = np.zeros([3,])
            overlap_matrix[0] = overlapi;overlap_matrix[1] = overlapj;overlap_matrix[2] = overlapk
            mini = np.where(overlap_matrix==np.min(overlap_matrix))[0][0]
            mask[coordsi[:,0],coordsi[:,1],mini]=1
            activeijk[i,0] = 1; activeijk[i,1] = mini
            
            
    ind = np.random.permutation(num_neurons)
    td = ti-tj-tk
    eq = (ti+tj+tk)/2.5
    
    igreater = ti - round(eq)
    
    pj = round((eq-tj)/eq*igreater)
    pk = round((eq-tk)/eq*igreater)
    ni =0
    ci = 0
    while (ni<pj)&(ci<num_neurons):
        #print(str(activei[ind[ni],0])+' : '+str(activek[ind[ni],0]))
        if (activei[ind[ci],0]==1)&(activej[ind[ci],0]==0):
            ni = ni + 1
            coordsi = np.array(regions[ind[ni]]["regions"]["coordinates"])-1
            maskj = np.zeros([dim,dim])
            maskj[coordsi[:,0],coordsi[:,1]]=1
            overlapjn = np.sum(maskj*mask[:,:,1])/coordsi.shape[0]
            
            if overlapjn==0:
                activei[ind[ci],0]=0
                activej[ind[ci],0] = 1
                mask[coordsi[:,0],coordsi[:,1],1]=1
                mask[coordsi[:,0],coordsi[:,1],0]=0
                mask[coordsi[:,0],coordsi[:,1],2]=0
        ci = ci+1
        
    ni =0
    ci = 0
    while (ni<pk)&(ci<num_neurons):
        #print(str(activei[ind[ni],0])+' : '+str(activek[ind[ni],0]))
        if (activei[ind[ci],0]==1)&(activek[ind[ci],0]==0):
            ni = ni + 1
            coordsi = np.array(regions[ind[ni]]["regions"]["coordinates"])-1
            maskk = np.zeros([dim,dim])
            maskk[coordsi[:,0],coordsi[:,1]]=1
            overlapkn = np.sum(maskk*mask[:,:,2])/coordsi.shape[0]
            
            if overlapkn==0:
                activei[ind[ci],0]=0
                activek[ind[ci],0] = 1
                mask[coordsi[:,0],coordsi[:,1],2]=1
                mask[coordsi[:,0],coordsi[:,1],0]=0
                mask[coordsi[:,0],coordsi[:,1],1]=0
        ci = ci+1

    for j in range(num_layers):
        mask[:,:,j] = cv2.erode(mask[:,:,j], kernel, iterations=1)
    maskt = np.zeros([512,512,num_layers])
    for il in range(num_layers):
        maskt[:,:,il] = cv2.resize(mask[:,:,il],(512,512))
    return maskt


def augment_data(*argv):
    assert len(argv)>1
    stack = argv[0]; mask = argv[1];

    if len(argv)<4:
        seqi_length = 64; seqj_length = 8; seq_overlap = 3
    else:
        seqi_length = argv[2]*argv[2]; seq_overlap = argv[3];
        
    x_seqf = np.zeros([16,seqj_length,128,128,seqi_length])
    y_seqf = np.zeros([16,128,128,3])
    
    x_seq = np.zeros([seqj_length,512,512,seqi_length])
        
    mean_stack = stack
    n_mean = mean_stack.shape[2]
    
    num_seq = round((n_mean-seq_overlap)/(seqj_length-seq_overlap))-1
    assert num_seq>seqi_length
    
    freedom_index = num_seq-seqi_length-1
    in1 = 0; in2 = in1+seqj_length
    for i in range(freedom_index): 
        in1 = in2-seq_overlap; in2 = in1 + seqj_length
        
    r,c,n = mean_stack.shape
    rn = 128; cn = 128
    in1 = round(np.random.rand()*in1); in2 = in1+seqj_length
           
    for seqi in range(seqi_length):
        seq_stack = mean_stack[:,:,in1:in2]
        print('iteration: '+str(seqi)+', in1: '+str(in1)+', in2: '+str(in2))
        in1 = in2 - seq_overlap; in2 = in1 + seqj_length
        for seqj in range(seqj_length):
            x_seq[seqj,:,:,seqi] = seq_stack[:,:,seqj]
    gc = 0
    for xsplit in range(4):
        for ysplit in range(4):
            r1 = xsplit*rn; r2 = r1+rn
            c1 = ysplit*cn; c2 = c1+cn

            x_seqf[gc,:,:,:,:] = x_seq[:,r1:r2,c1:c2,:]
            y_seqf[gc,:,:,:] = mask[r1:r2,c1:c2,:]       
            gc = gc+1
            
    return x_seqf,y_seqf
            