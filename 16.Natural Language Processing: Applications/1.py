import os
import torch
from torch import nn
from d2l import torch as d2l 

#import datasets

def read_imdb(data_dir,is_train):
    data,label=[],[]
    for label in ('pos','neg'):
        folder_name = os.path.join(data_dir,'train' if is_train else 'test' , label)
        for file in os.listdir(folder_name):
            with open(os.path.join(folder_name,file),'rb') as f:
                review = f.read().decode('utf-8').replace('\n','')
                data.append(review)
                labels.append(1 if label == 'pos' else 0)
    return data,labels
#@save
def load_data_imdb(batch_size,num_steps=500):
    data_dir = d2l.download_extract('ac1Imdb','ac1Imdb')
    train_data = read_imdb(data_dir,True)
    test_data = read_imdb(data_dir,False)
    train_tokens = d2l.tokenize(train_data[0],token='word')
    test_tokens = d2l.tokenize(test_data[0],token='word')
    vocab = d2l.Vocab(train_tokens,min_freq = 5)
    train_features = torch.tensor([d2l.truncate_pad(vocab[line],num_steps,vocab['<pad>']) for line in train_tokens])
    test_features = torch.tensor([d2l.truncate_pad(vocab[line],num_steps,vocab['<pad>']) for line in test_tokens])
    train_iter = d2l.load_array((train_features,torch.tensor(train_data[1])),batch_size)
    test_iter = d2l.load_array((test_features,torch.tensor(test_data[1])),batch_size,is_train=False)
    return train_iter,test_iter,vocab
    
