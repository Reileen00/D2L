import numpy as np 
from scipy.spatial import distance_matrix
from d2l import torch as d2l

def lin_func(x,n_samples):
    preds = np.zeros((n_sample,x.shape[0]))
    for ii in range(n_sample):
        w = np.random.normal(0,1,2)
        y = w[0]+w[1]*x
        preds[ii,:]=y
    return preds
def rbfkernel(x1,x2,ls=4.):
    dist = distance_matrix(np.expand_dims(x1,1),np.expand_dims(x2,1))
    return np.exp(-(1./ls/2)*(dist**2))