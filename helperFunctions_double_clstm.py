# -*- coding: utf-8 -*-
"""
A collection of utility functions
"""
from PIL import Image
import os,scipy.io,json,fnmatch,cv2
import numpy as np
from math import sqrt
from poissonBlending import blend
from scipy import stats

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
        imgStack = readtiff(img_path,num_read)
    else:
        imgStack = readtiff(img_path,num_read)
    
    reg_path = os.path.join(path,'regions')
    dims = [512,512]
    if len(argv)>2:
        regions = readJSON(reg_path,dims)
    else:
        regions = load_mat_masks(mat_file)
        
    mask = tomask(regions,dims)
    
    return imgStack, mask, regions
    
    
    
'''def browsefile():
    root = tk.Tk()
    root.withdraw()

    file_path = fd.askopenfilename()
    path, file = os.path.split(file_path)
    return(path,file)'''
        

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
    
def deleteNeurons(maskO,regions,delp,dthresh):
    '''
    Inputs:
        maskO : original mask of neurons
    regions: list of neurons coordinates (read from json file)
    delp : %age of new neurons to be deleted
    dthresh : distance threshold for determining if neuron touch each other
    
    Outputs:
        maskn : new mask'''

    
    # extract center of mass and radius of neuron
    # center of mass is the middle coordinate and radius is the half distance between max
    # and min coordinates (either x or y)
    # 1st column contains radius, 2nd column contains x-coordinate of the centroid 
    # (column) and 3rd column contains y-coordinate (row)
    proRegs = np.zeros([len(regions),3])
    
    for i in range(len(regions)):
        ct = regions[i]
        coords = np.array(ct["coordinates"])
        proRegs[i,0] = 0.5*float(max([np.max(coords[:,0])-np.min(coords[:,0]),\
               np.max(coords[:,1])-np.min(coords[:,1])]))
        proRegs[i,1] = .5*float(np.max(coords[:,0])+np.min(coords[:,0]))
        proRegs[i,2] = .5*float(np.max(coords[:,1])+np.min(coords[:,1]))
        
    d = np.zeros([len(regions),len(regions)])
    for i in range(len(regions)):
        for j in range(len(regions)):
            d[i,j] = sqrt((proRegs[i,2]-proRegs[j,2])**2+\
            (proRegs[i,1]-proRegs[j,1])**2)
            if i==j:
                d[i,j]=1000
            
    count = 0
    delnum = int(np.round(delp[0]*len(regions)))
    maskdn = np.zeros(np.shape(maskO))
    maskrn = np.zeros(np.shape(maskO))
    countn = 0
    regionsn = list()
    ri = np.random.permutation(len(regions))
    for i in range(len(regions)):
        if np.min(d[:,ri[i]])>dthresh and count<delnum:
            count = count+1
            #r,c = np.where(maskO==i+1)
            ct = regions[ri[i]]
            coords = np.array(ct["coordinates"])
            r = coords[:,0]; c = coords[:,1]
            
            for j in range(len(r)):
                maskdn[r[j],c[j]]= count
        else:
            regionsn.append(regions[ri[i]])
            countn = countn+1
            #rn,cn = np.where(maskO==i+1)
            ct = regions[ri[i]]
            coords = np.array(ct["coordinates"])
            rn = coords[:,0]; cn = coords[:,1]
            for jn in range(len(rn)):
                maskrn[rn[jn],cn[jn]]= countn
            
    
    return maskdn,maskrn,regionsn
            

def addNeurons(maskO,img_src,regions,addp,dthresh):
    '''Inputs:
    maskO : original mask of neurons
    img_src : original image stack
    regions: list of neurons coordinates (read from json file)
    addp : %age of new neurons added
    dthresh : distance threshold for determining if neuron touch each other
    
    Outputs:
    maskn : new mask
    img_src_n : source stack for image compositing'''
    
    
    proRegs = np.zeros([len(regions),3])
    # extract center of mass and radius of neuron
    # center of mass is the middle coordinate and radius is the half distance between max
    # and min coordinates (either x or y)
    # 1st column contains radius, 2nd column contains x-coordinate of the centroid 
    # (column) and 3rd column contains y-coordinate (row)
    for i in range(len(regions)):
        ct = regions[i]
        coords = np.array(ct["coordinates"])
        proRegs[i,0] = 0.5*float(max([np.max(coords[:,0])-np.min(coords[:,0]),\
               np.max(coords[:,1])-np.min(coords[:,1])]))
        proRegs[i,1] = .5*float(np.max(coords[:,0])+np.min(coords[:,0]))
        proRegs[i,2] = .5*float(np.max(coords[:,1])+np.min(coords[:,1]))
    
    # create neurons with random centroids. 1st column contains x-ccordinate (column)
    # and 2nd column contains y-coordinate (row) of a centroid
    xc = 15+np.random.rand(len(regions))*(maskO.shape[1]-30)
    xc=np.round(xc)
    yr = 15+np.random.rand(len(regions))*(maskO.shape[0]-30)
    yr=np.round(yr)
    newLoc = np.zeros([len(regions),2])
    newLoc[:,0] = xc
    newLoc[:,1] = yr
    # find distance of all newly created centroids from original centroids of neurons
    d = np.zeros([len(regions),len(regions)])
    for i in range(len(regions)):
        for j in range(np.shape(newLoc)[0]):
            d[i,j] = sqrt((proRegs[i,2]-newLoc[j,1])**2+\
            (proRegs[i,1]-newLoc[j,0])**2)
            if i==j:
                d[i,j]=1000
            
    # find out one by one if newly created centroid does not touch any original neuron
    count = 0
    addnum = int(np.round(addp[0]*len(regions)))
    maskn = np.zeros(np.shape(maskO)) # new mask   
    img_src_n = np.zeros(np.shape(img_src)) # new source image
    img_src_n = img_src_n.astype(np.int64)
    regionsn=regions
    for i in range(len(regions)):
        if np.min(d[:,i])>dthresh:
            count = count+1
            if count>addnum:
                break
            ct = regions[i]
            ctn=ct
            coords = np.array(ct["coordinates"])
            r = coords[:,0]; c = coords[:,1]
            coordsn = coords
            dr = newLoc[i,0] - 0.5*(np.max(r)+np.min(r))
            dc = newLoc[i,1] - 0.5*(np.max(c)+np.min(c))
            nr = r+dr; nr = nr.astype(int)
            nc = c+dc; nc = nc.astype(int)
            coordsn[:,0] = nr
            coordsn[:,1] = nc
            ctn["coorinates"]=coordsn
            ctn["id"] = ct["id"]+1000
            regionsn.append(ctn)
            for j in range(len(r)):
                maskn[nr[j],nc[j]]= 255
                
                img_src_n[nr[j],nc[j],:] = img_src[r[j],c[j],:]
                # in new source image, copy neuron from original source image onto
                # the newly created location in all of slices
    return maskn,img_src_n,regionsn
    
def inpaintPDE(Img,mask,params):
    '''
    This function accepts an image, an inpainting mask as arguments and then inpaints
    the image acoording to the mask and parameters
    Inputs:
        Img: Source image (Rows by Cols)
        mask: Inpainting mask
        params: parameters for inpainting 
        
    Outputs:
        r_img: inpainted image
    '''
    rows,cols = np.where(mask>0)
    r_img = np.double(Img)
    alpha = params["alpha"]
    niter = params["niter"]
    step = params["step"]
    
    for i in range(niter):
        for j in range(len(rows)):
            y = rows[j]
            x = cols[j]
            sec_grad = r_img[y-1,x]+r_img[y+1,x]+r_img[y,x-1]+r_img[y,x+1]-4*r_img[y,x]
            r_img[y,x] = r_img[y,x]+alpha*sec_grad
        alpha = alpha*step
    
    return r_img
    

def inpaintAndCompositeStack(stack,mask,regions,params):
    '''
    This function inpints and composites a whole stack of images. It accepts a stack,
    regions of neurons (read from json file which contains coordinates of each neuron)
    and then apply custum designed inpainting and compositing procedure to the whole
    stack. The reuls is a new stack created from the old one with different pattern
    of neuronal activity
    Inputs: 
        stack: image stack of neuronal acitivity (calcium imaging data)
        mask: mask of neurons
        regions: list of coordinates for all neurons
        params: parameters for inpainting
        
    Outputs:
        stackn: newly created stack with different pattern of neuronal activity
    '''
    addp = params["addp"] # percentage of new neurons to add
    delp = params["delp"] # percentage of neurons to delete from original stack
    dthresh = params["dthresh"] # distace threshold between neurons
    
    maskdn,maskdrn,regionsdn = deleteNeurons(mask,regions,delp,dthresh)
    # deletion mask for neurons
    
    maskan,stack_src,regionsan = addNeurons(maskdrn,stack,regionsdn,addp,dthresh)
    # addition mask and new source stack for compisiting
    
    rows,cols,channels = stack.shape # shape of original stack
    stackn = np.zeros(stack.shape) # new stack
    tmp = np.zeros([rows,cols]) # temporary variable to hold processed slices
    
    for i in range(channels):
        tmps = stack_src[:,:,i] # extract a slice from source stack
        tmp = stack[:,:,i] # extract a slice from original stack
        tmp = inpaintPDE(tmp,maskdn,params) # inpaint original slice with deletion mask
        stackn[:,:,i] = blend(tmp, tmps, maskan, offset=(0, 0)) # compsite
    return stackn,regionsan
    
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

def avgNeuronActStats(stack,regions):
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
        region_stack_mean=np.mean(region_stack,0)
        #region_stack_mean = np.reshape(np.array(region_stack_mean),[numImgs,1])
        avg_neuron_act[:,i] = region_stack_mean
        
    actMean = np.mean(avg_neuron_act,0)
    actStd = np.std(avg_neuron_act,0)
    return avg_neuron_act,actMean,actStd

def getProbMask(stack,stack_small,regions,actMean,actStd):
    '''
    This functions create a probability mask for a smaller section of the stack. It
    estimates the probability of a region containing an active neuron over all the frames
    in smaller stack by comparing the cumulative density function of mean neuronal
    activity of that region to global neuronal activity over whole stack
    
    Inputs:
        stack: Complete neuron activity stack
        stack_small: small subset of the bigger stack
        regions: list of coordinates for all the neurons
        actMean: mean activity values for all the neurons
        actStd: std of neuronal activity
        
    Outputs:
        target_mask: 3 layerd mask with same width and height as original stack
        1st layer have probabilities for all pixels if they belong to an active neuron
        region. 2nd layer are neurons region boundaries. 3rd layers is a binary mask
        for pixels if they belong to background.
    '''
    rows,cols,layers = stack_small.shape # dimensions of small stack
    target_mask = np.zeros([rows,cols,3]) # 3 layered target mask
    target_mask[:,:,2]= np.ones([rows,cols]) # Initialize background mask as all ones
    b_mask = np.zeros([rows,cols]) # boundary mask
    n_mask = np.zeros([rows,cols]) # neurons mask
    bg_mask = np.ones([rows,cols]) # background mask
    
    for i in range(len(regions)-250):
        b_maskt = np.zeros([rows,cols]) # boundary mask for a single neuron
        coords = regions[i]["coordinates"] # extract coordinates for neuron i
        x = np.array(coords)[:,0]
        y = np.array(coords)[:,1]
        stackn = stack_small[x,y,:] # extract data from all slices for neuron i
        stacknm = np.mean(stackn,0) # average over all coordinates
        stackcdf = stats.norm.cdf(stacknm,loc=actMean[i],scale=actStd[i])
        # calculate CDF using mean and std from the bigger stack
        if np.max(stackcdf)>0.75: # if max CDF is greater than 0.5, neuron present
            b_maskt[x,y] = 1 # neuron i mask
            b_mask = contoursMask(b_maskt,b_mask) # boundaries for neuron i
            n_mask[x,y] = np.max(stackcdf) #assign max CDF to neuron mask
            xit,yit = np.where(np.logical_and(n_mask>0,b_mask>0))
            b_mask[xit,yit] = 1 - np.max(stackcdf)
            bg_mask[x,y]=1 - np.max(stackcdf) 
            bg_mask[n_mask>0] = 0 
            
             
    target_mask[:,:,0] = n_mask
    target_mask[:,:,1] = b_mask
    target_mask[:,:,2] = bg_mask
    return target_mask

def getProbMask_nb(stack,stack_small,regions,actMean,actStd):
    rows,cols,layers = stack_small.shape # dimensions of small stack
    target_mask = np.zeros([rows,cols,2]) # 3 layered target mask
    target_mask[:,:,1]= np.ones([rows,cols]) # Initialize background mask as all ones
    n_mask = np.zeros([rows,cols]) # neurons mask
    bg_mask = np.ones([rows,cols]) # background mask
    
    for i in range(len(regions)):
        coords = regions[i]["coordinates"] # extract coordinates for neuron i
        x = np.array(coords)[:,0]
        y = np.array(coords)[:,1]
        stackn = stack_small[x,y,:] # extract data from all slices for neuron i
        stacknm = np.mean(stackn,0) # average over all coordinates
        stackcdf = stats.norm.cdf(stacknm,loc=actMean[i],scale=actStd[i])
        # calculate CDF using mean and std from the bigger stack
        if np.max(stackcdf)>0.75: # if max CDF is greater than 0.5, neuron present
            n_mask[x,y] = np.max(stackcdf) #assign max CDF to neuron mask
            bg_mask[x,y]=1 - np.max(stackcdf) 
            
             
    target_mask[:,:,0] = n_mask
    target_mask[:,:,1] = bg_mask
    return target_mask
    
def contoursMask(b_maskt,b_mask):
    b_maskt = b_maskt.astype(np.uint8)
    kernel = np.ones((3,3),np.uint8)   
    im2, contours, hierarchy = cv2.findContours(b_maskt,cv2.RETR_TREE,cv2.CHAIN_APPROX_NONE)
    contours = np.array(contours[0])
    rowsc = contours.shape[0]
    contours = np.reshape(contours,[rowsc,2])
    b_mask[contours[:,1],contours[:,0]]=1
    b_mask = cv2.dilate(b_mask,kernel,iterations = 1)
    return b_mask

def readNeuronsData(stack,regions,seql,boudary_choice,num_layers,r_scale):
    r,c,n = stack.shape
    r=int(r/r_scale);c=int(c/r_scale)
    num_seq = int(n/seql)
    x_seq = np.zeros([num_seq,seql,r,c])
    if num_layers>1:
        
        if boudary_choice:
            y_seq = np.zeros([num_seq,r,c,3])
        else:
            y_seq = np.zeros([num_seq,r,c,2])
    else:
        y_seq = np.zeros([num_seq,r,c])
        
        
        
    avg_neuron_act,actMean,actStd = avgNeuronActStats(stack,regions)
    for stackCounter in range(num_seq):
        in1 = stackCounter*seql;
        in2 = stackCounter*seql+seql
        stack_s = stack[:,:,in1:in2]
        if boudary_choice:
            t_mask = getProbMask(stack,stack_s,regions,actMean,actStd)
        else:
             t_mask = getProbMask_nb(stack,stack_s,regions,actMean,actStd)   
        
        for fi in range(seql):
            if r_scale==1:
                x_seq[stackCounter,fi,:,:] = stack_s[:,:,fi]
            else:
                imgs = cv2.resize(stack_s[:,:,fi],(r,c))
                x_seq[stackCounter,fi,:,:] = imgs
        
        if r_scale==1:
            if num_layers>1:
                y_seq[stackCounter,:,:,:] = t_mask
            else:
                y_seq[stackCounter,:,:] = t_mask[:,:,0]
        else:
            if num_layers>1:
                y_seq[stackCounter,:,:,:] = cv2.resize(t_mask,(r,c))
            else:
                y_seq[stackCounter,:,:] = cv2.resize(t_mask[:,:,0],(r,c))
            
        if (stackCounter+1)%25==0:
            perc = 100*(stackCounter+1)/num_seq
            print(str(perc)+'% data converted into sequences')
        
    return x_seq,y_seq

def sum_stack(stack,n):
    stacks = stack.shape
    nn = int(stacks[2]/n)
    stackn = np.zeros([stacks[0],stacks[1],nn])
    for i in range(nn):
        in1 = i*n;in2=in1+n;
        stackn[:,:,i] = np.mean(stack[:,:,in1:in2],axis=2)
        
    return stackn

def load_mat_masks(mat_file):
    masks = scipy.io.loadmat(mat_file)["FinalMasks"]
    w,h,n = masks.shape
    del_w = int((512-w)/2);del_h = int((512-h)/2)
    ids = np.random.permutation(n)
    regions = list()
    for i in range(n):
        img_mask = masks[:,:,i]
        r,c = np.where(img_mask>0);r=r + del_h; c = c + del_w
        r = np.reshape(np.asarray(r),[len(r),1])
        c = np.reshape(np.asarray(c),[len(c),1])
        rc=np.concatenate((r,c),axis=1)
        regions.append({"coordinates":rc,"id":ids[i]})
    return regions
    
