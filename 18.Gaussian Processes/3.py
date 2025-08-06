import math
import os
import gpytorch
import matplotlib.pyplot as plt 
import numpy as np 
import torch
from scipy import optimize
from scipy.spatial import distance_matrix
from d2l import torch as d2l

def data_marker1(x,sig):
    return np.sin(x) + 0.5*np.sin(4*x) + np.random.randn(x.shape[0])*sig

ell_est=0.4
post_sig_est=0.5

def neg_MLL(pars):
    K = d2l.rbfkernel(train_x,train_x,ls=pars[0])
    kernel_term = -0.5*train_y @ \
            np.linalg.inv(K+pars[1]**2*np.eye(train_x.shape[0]))@train_y
    logdet=-0.5*np.log(np.linalg.det(K + pars[1]** 2 *\
            np.eye(train_x.shape[0])))
    const = -train_x.shape[0]/2.*np.log(2*np.pi)
    return -(kernel_term + logdet + const)
learned_hypers = optimize.minimize(neg_MLL,x0=np.array([ell_est,post_sig_est]),bounds=((0.01,10.),(0.01,10.)))
ell = learned_hypers.x[0]
post_sig_est = learned_hypers.x[1]

K_x_xstar = d2l.rbfkernel(train_x,test_x,ls=ell)
K_x_z = d2l.rbfkernel(train_x,train_x,ls=ell)
K_xstar_xstar = d2l.rbfkernel(test_x,test_x,ls=ell)
post_mean = K_x_xstar.T@np.linalg.inv((K_x_x + \
            post_sig_est**2*np.eye(train_x.shape[0])))@train_y
post_cov = K_xstar_xstar - K_x_xstar.T@np.linalg.inv((K_x_x + \
            post_sig_est** 2 * np.eye(train_x.shape[0])))@K_x_xstar

lw_bd = post_mean - 2* np.sqrt(np.diag(post_cov))
up_bd = post_mean + 2*np.sqrt(np.diag(post_cov))