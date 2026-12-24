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
        print(num_read)
        if num_read>0:
            imgStack = readtiff(img_path,num_read)
        else:
            imgStack = readtiff(img_path)
    
    if len(argv)>2:
        n_sum = argv[2]
        imgStack = sum_stack(imgStack,n_sum)
        imgStack = normalize(imgStack)
    if len(argv)>3:
        filter_params = argv[3]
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
        im = np.zeros(shape = [r,c,numfiles],dtype=np.int)
            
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


def tomask(regions,dims):
    mask = np.zeros(dims)
    for i in range(len(regions)):
        r = regions[i]
        coords = r["coordinates"]
        for j in range(len(coords)):
            ct = coords[j]
            xm = ct[0]
            ym = ct[1]
            mask[xm,ym] = i+1
    mask=mask.astype(np.int)
    return mask

def readJSON(path,dims):    
    folderpath = os.path.dirname(path)
    jsonfile = os.path.join(folderpath, 'regions','regions.json')
    with open(jsonfile) as f:
        regions = json.load(f)
    
    return regions
    


def sum_stack(stack,n):
    stacks = stack.shape
    nn = int(stacks[2]/n)
    stackn = np.zeros([stacks[0],stacks[1],nn])
    for i in range(nn):
        in1 = i*n;in2=in1+n;
        stackn[:,:,i] = np.mean(stack[:,:,in1:in2],axis=2)
        
    return stackn

def load_mat_masks(path):
    jsonfile = os.path.join(path, 'regions','regionsm.json')
    with open(jsonfile) as f:
        regions = json.load(f)
    
    return regions
    

def spatial_split(x_seq,y_seq,r_scale,c_scale):
    bn,seql,r,c = x_seq.shape
    rn = int(r/r_scale)
    cn = int(c/c_scale)
    n_scale = r_scale*c_scale
    bnr = int(bn*n_scale)
    x_seqr = np.random.rand(bnr,seql,rn,cn)
    y_seqr = np.random.rand(bnr,rn,cn)
    b_counter = 0
    for bi in range(bn): # iterate through all instances
        #for bni in range(n_scale): # iterate through all splits
        for i in range(r_scale):
            for j in range(c_scale):
                inr1 = i*rn ; inr2 = inr1 + rn
                inc1 = j*cn ; inc2 = inc1 + cn
                
                
                xt = x_seq[bi,:,inr1:inr2,inc1:inc2]
                xt = np.reshape(xt,[1,seql,rn,cn])
                x_seqr[b_counter,:,:,:] = xt
                
                yt = y_seq[bi,inr1:inr2,inc1:inc2]
                yt = np.reshape(yt,[1,rn,cn])
                y_seqr[b_counter,:,:] = yt
                b_counter = b_counter+1
                
    return x_seqr,y_seqr
    
def window_norm(act,win_len):
    s = act.shape
    num_win = int((s[0]+win_len)/win_len)
    num_neurons = s[1]
    actr = act
    for i in range(num_neurons):
        n_act = act[:,i]
        n_actt = np.zeros(n_act.shape)
        for j in range(num_win):
            in1 = j*win_len; in2 =  in1 + win_len
            if in2>act.shape[0]:
                in2 = act.shape[0]
            maxi = .5*(np.max(n_act[in1:in2])+np.max(n_act));
            mini = np.min(n_act[in1:in2])/2
            #mini = np.min(n_act[in1:in2])
            n_actt[in1:in2] = (n_act[in1:in2]-mini)/(maxi-mini)
        actr[:,i] = n_actt
        
    return actr

def corr_stack(stack,n):
    stacks = stack.shape
    nn = int(stacks[2]/n)
    stackn = np.zeros([stacks[0],stacks[1],nn])
    for i in range(nn):
        in1 = i*n;in2=in1+n;
        stack_cs = stack[:,:,in1:in2]
        stackn[:,:,i] = local_correlations_fft(stack_cs, eight_neighbours=True, \
                            swap_dim=True, opencv=True, rolling_window = None)
        
    return stackn
            
    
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



def augmentData(*argv):
    #readNeuronsData(stack,regions,seql)
    assert len(argv)>2
    stack = argv[0]; regions = argv[1]; spike_times = argv[2]; seql = argv[3];aug_choice = argv[4]; num_layers = argv[5]
    r,c,n = stack.shape
    if aug_choice<0:
        num_seq = spike_times.shape[1]*16
    else:
        num_seq = spike_times.shape[1]*aug_choice
    
    rn = 128;cn = 128
    x_seq = np.zeros([num_seq,seql,rn,cn])
    if num_layers==1:
        y_seq = np.zeros([num_seq,rn,cn])
    else:
        y_seq = np.zeros([num_seq,rn,cn,num_layers])
     
    in1 = 0; in2 = in1+seql
    gc = 0
    stackn = np.zeros([seql,512,512])
    
    kernel = np.ones((5,5), np.uint8)
    
    for i in range(spike_times.shape[1]):
        b_mask = np.zeros([504,504])
        print(gc+1)
        stackt = stack[5:508,5:508,in1:in2]
        in1 = in2-4;in2 = in1+seql
        if num_layers==1:
            maskt = np.zeros([504,504])
        elif num_layers==2:
            maskt = np.zeros([504,504,num_layers])
            maskt[:,:,1] = np.ones([504,504])
        elif num_layers==3:
            maskt = np.zeros([504,504,num_layers])
            maskt[:,:,1] = np.ones([504,504])
            
        spike_timest = spike_times[:,i]
        active_neurons = np.where(spike_timest>0)
        for j in range(len(active_neurons[0])):
            bmaskt = np.zeros([504,504])
            coords = np.array(regions[active_neurons[0][j]]["regions"]["coordinates"])-1
            bmaskt[coords[:,0],coords[:,1]]=1
            if num_layers==1:
                maskt[coords[:,0],coords[:,1]]=1
            elif num_layers==2:
                maskt[coords[:,0],coords[:,1],0]=1
                maskt[coords[:,0],coords[:,1],1]=0
            else:
                maskt[coords[:,0],coords[:,1],0]=1
                maskt[coords[:,0],coords[:,1],1]=0
                b_mask = contours_mask(bmaskt,b_mask)
                maskt[:,:,2] = b_mask
        if num_layers==1:
            maskt = cv2.erode(maskt, kernel, iterations=1)
        else:
            for j in range(num_layers):
                maskt[:,:,j] = cv2.erode(maskt[:,:,j], kernel, iterations=1)
                
        for k in range(seql):
            imgt = stackt[:,:,k]
            imgt = cv2.resize(imgt,(512,512))
            stackn[k,:,:] = imgt
            
        if num_layers==1:
            maskt = cv2.resize(maskt,(512,512))
        else:
            masktt = maskt
            maskt = np.zeros([512,512,num_layers])
            for il in range(num_layers):
                maskt[:,:,il] = cv2.resize(masktt[:,:,il],(512,512))
            if num_layers==3:
                maskn = maskt[:,:,1]
                maskfb = maskt[:,:,0]
                maskn[maskfb>0] = 0
                maskfb = maskt[:,:,2]
                maskn[maskfb>0] = 0
                maskt[:,:,1] = maskn
                
        
        for xsplit in range(4):
            for ysplit in range(4):
                r1 = xsplit*rn; r2 = r1+rn
                c1 = ysplit*rn; c2 = c1+cn
                
                x_seq[gc,:,:,:] = stackn[:,r1:r2,c1:c2]
                if num_layers==1:
                    y_seq[gc,:,:] = maskt[r1:r2,c1:c2]
                else:
                    for il in range(num_layers):
                        y_seq[gc,:,:,il] = maskt[r1:r2,c1:c2,il]
                gc = gc+1
            
    return x_seq,y_seq

def contours_mask(b_maskt,b_mask):
    b_maskt = b_maskt.astype(np.uint8)
    kernel = np.ones((3,3), np.uint8)
    img_dilation = cv2.dilate(b_maskt, kernel, iterations=1)
    img_dilation = img_dilation.astype(np.uint8)
    b_maskd = img_dilation-b_maskt
    b_mask[b_maskd>0]=1
    return b_mask
    '''b_mask = np.zeros([504,504])
    b_maskt = b_maskt.astype(np.uint8)
    im2, contours, hierarchy = cv2.findContours(b_maskt,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    contours = np.array(contours[0])
    rowsc = contours.shape[0]
    contours = np.reshape(contours,[rowsc,2])
    b_mask[contours[:,1],contours[:,0]]=1
    return b_mask'''
    
    
def overlap_mask(regions,dim):
    num_neurons = len(regions)
    mask = np.zeros([dim,dim,3])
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

    return mask
            