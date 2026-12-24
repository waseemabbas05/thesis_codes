# -*- coding: utf-8 -*-
"""
A collection of utility functions
"""
from PIL import Image
import os,json,fnmatch,cv2
import numpy as np
from summary_images import local_correlations_fft
from create_masks import getProbMask,getProbMask_nb,getProbMask_simple,getProbMask_act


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
    if (len(argv)>1)&argv[1]>0:
        num_read = argv[1]
        imgStack = readtiff(img_path,num_read)
    else:
        imgStack = readtiff(img_path)
    
    if len(argv)>2:
        n_sum = argv[2]
        Simgstack = sum_stack(imgStack,n_sum)
        imgStack = normalize(imgStack)
    if len(argv)>3:
        filter_params = argv[3]
        imgStack = apply_homo_3(stack,a,b,filter_params)
    reg_path = os.path.join(path,'regions')
    dims = [512,512]
    if len(argv)<3:
        regions = readJSON(reg_path,dims)
    else:
        print('getting corrected masks')
        regions = load_mat_masks(path)
        
    mask = tomask(regions,dims)
    
    return imgStack, mask, regions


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
            print('haha 1')
            numfiles = numfiles
        else:
            print('haha 2')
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
    

    
def getMeanStack(stack,regions):
    '''
    This function averages neuron activity over a mask of a specific neuron. All the
    pixels belonging to a specific neuron are replaced with mean value of all the 
    neuron pixels
    Inputs:
        stack: 3D stack of neuron activity
        regions: list of coordinates for all the neurons
        mask: binary mask of neurons
        
    Outputs:
        stackm: averaged neuron activity stack
    '''
    rows,cols,chan = stack.shape
    stackm = np.zeros([rows,cols,chan])
    for i in range(chan):
        stacks = stack[:,:,i]
        Imgst = np.zeros([rows,cols])
        if i==chan-1:
            Imgst = Imgst+1
        for j in range(len(regions)):
                #cx,ry = np.where(mask==j+1) #x-coordinate
                coords = regions[j]["coordinates"]
                cx = np.array(coords)[:,0]
                ry = np.array(coords)[:,1]
                Imgst[cx,ry] = np.mean(abs(stacks[cx,ry]))
                
        stackm[:,:,i]=Imgst

    #d=np.repeat(np.max(stackm,2)[:,:,np.newaxis], chan, axis=2)/127
    #stackm1 = (stackm/np.repeat(np.max(stackm,2)[:,:,np.newaxis], chan, axis=2))
    #stackm = stackm1*d
    return stackm

def avgNeuronActStats(*argv):
    assert len(argv)>1
    stack = argv[0]
    regions = argv[1]
    '''
    This function extracts statistics for all the neurons over complete stack
    Inputs: 
        stack: Neuron activity stack
        regions: list of coordinates for all the neurons
        
    Outputs:
        avg_neuron_act: Average neuron activity in all frames of a stack (dimensions
        Number of frames in stack by number of neurons)
        actMean: Global mean activity for all neurons (dimensions: number of neurons by 1)
        actMean: Global std for all neurons (dimensions: number of neurons by 1)
    '''
    numImgs = stack.shape[2]
    avg_neuron_act = np.zeros([numImgs,len(regions)])
    
    for i in range(len(regions)):
        #print('Stats for region: '+str(i+1)+ ' being computed')
        coords = regions[i]["coordinates"]
        x = np.array(coords)[:,0]
        y = np.array(coords)[:,1]
        region_stack=stack[x,y,:]
        rsm=np.mean(region_stack,0)
        maxi = .5*(1+np.max(rsm))
        mini = .5*np.min(rsm)
        region_stack_mean = (rsm-mini)/(maxi-mini)
        #region_stack_mean = np.reshape(np.array(region_stack_mean),[numImgs,1])
        avg_neuron_act[:,i] = region_stack_mean
    
    if len(argv)>2:
        window_len = argv[2]
        avg_neuron_act = window_norm(avg_neuron_act,window_len)
        
    actMean = np.mean(avg_neuron_act,0)
    actStd = np.std(avg_neuron_act,0)
    actMax = np.max(avg_neuron_act,0)
    return avg_neuron_act,actMean,actStd,actMax



def readNeuronsData(*argv):
    #readNeuronsData(stack,regions,seql,boundary_choice,num_layers,r_scale)
    assert len(argv)>2
    stack = argv[0]; regions = argv[1]; seql = argv[2]; boundary_choice = argv[3]
    num_layers = argv[4]
    r,c,n = stack.shape
    if len(argv)>5:
        re_scale = argv[5]
        r=int(r/re_scale);c=int(c/re_scale)
        
    
    
    num_seq = int(n/seql)
    x_seq = np.zeros([num_seq,seql,r,c])
    if num_layers>1:  
        if boundary_choice:
            y_seq = np.zeros([num_seq,r,c,3])
        else:
            y_seq = np.zeros([num_seq,r,c,2])
    else:
        y_seq = np.zeros([num_seq,r,c])
        
        
    
    if isinstance(regions, str):
        Masks = np.load(os.path.join(regions,'FinalMasks.npy'))
    else:
        if len(argv)>6:
            avg_neuron_act,actMean,actStd,actMax = \
            avgNeuronActStats(stack,regions,argv[6]*seql)
        else:
            avg_neuron_act,actMean,actStd,actMax = avgNeuronActStats(stack,regions)
    
        
    
    for stack_counter in range(num_seq):
        in1 = stack_counter*seql;
        in2 = stack_counter*seql+seql
        
        if in1<seql:
            inb1=0;inb2=2*seql
        if (in1>seql)&(in2<stack.shape[2]):
            inb1 = in1-seql; inb2 = in1+seql
        if in2>stack.shape[2]-seql:
            inb1 = in1 - 2*seql; inb2 = in2;
        stack_s = stack[:,:,in1:in2]
        
        if isinstance(regions, str):
            t_mask = Masks[:,:,stack_counter]
        else:
            if boundary_choice:
                act_max = .5*np.mean(avg_neuron_act[inb1:inb2,:],axis=0)+\
                .5*np.max(avg_neuron_act,axis=0)
                #act_min = np.min(avg_neuron_act[inb1:inb2,:],axis=0)
                t_mask = getProbMask_act(stack_s,regions,act_max) 
            else:
                act_max = .5*np.mean(avg_neuron_act[inb1:inb2,:],axis=0)+\
                .5*np.max(avg_neuron_act,axis=0)
                #act_min = np.min(avg_neuron_act[inb1:inb2,:],axis=0)
                t_mask = getProbMask_act(stack_s,regions,act_max) 

        for fi in range(seql):
            if re_scale==1:
                x_seq[stack_counter,fi,:,:] = stack_s[:,:,fi]
            else:
                imgs = cv2.resize(stack_s[:,:,fi],(r,c))
                x_seq[stack_counter,fi,:,:] = imgs
        
        if re_scale==1:
            if num_layers>1:
                y_seq[stack_counter,:,:,:] = t_mask
            else:
                if len(t_mask.shape)>2:
                    y_seq[stack_counter,:,:] = t_mask[:,:,0]
                else:
                    y_seq[stack_counter,:,:] = t_mask
                
        else:
            if num_layers>1:
                y_seq[stack_counter,:,:,:] = cv2.resize(t_mask,(r,c))
            else:
                if len(t_mask.shape)>2:
                    y_seq[stack_counter,:,:] = cv2.resize(t_mask[:,:,0],(r,c))
                else:
                    y_seq[stack_counter,:,:] = cv2.resize(t_mask,(r,c))
                
            
        if (stack_counter+1)%25==0:
            perc = 100*(stack_counter+1)/num_seq
            print(str(perc)+'% data converted into sequences')
        
    '''if len(argv)>6:
        r_scale = argv[6]; c_scale = argv[7]
        x_seq,y_seq = spatial_split(x_seq,y_seq,r_scale,c_scale) '''
    return x_seq,y_seq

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
    stack = argv[0]; regions = argv[1]; spike_times = argv[2] seql = argv[3];aug_choice = argv[4] 
    r,c,n = stack.shape
    if aug_choice<0:
        num_seq = n*16
    else:
        num_seq = n*aug_choice
        
    x_seq = np.zeros([num_seq,seql,r,c])
    y_seq = np.zeros([num_seq,r,c])
        
        
    
    if isinstance(regions, str):
        Masks = np.load(os.path.join(regions,'FinalMasks.npy'))
   