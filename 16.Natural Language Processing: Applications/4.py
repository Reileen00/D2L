import os
import re
import torch
from torch import nn
from d2l import torch as d2l

def read_snli(data_dir,is_train):
    def extract_text(s):
        #.....
        return s.strip()
class SNLIDataset(torch.utils.data.Dataset):
    def __init__(self,dataset,num_steps,vocab=None):
        self.num_steps =num_steps
        all_premise_tokens = d2l.tokenize(dataset[0])
        all_hypothesis_tokens = d2l.tokenize(dataset[1])
        if vocab is None:
            self.vocab=d2l.Vocab(all_premise_tokens+all_hypothesis_tokens,min_freq=5,reserved_tokens=['<pad>'])
        else:
            self.vocab = vocab
        self.premises = self._pad(all_premise_tokens)
        self.hypotheses = self._pad(all_hypothesis_tokens)
        self.labels = torch.tensor(dataset[2])

    def _pad(self,lines):
        return torch.tensor([d2l.truncate_pad(self.vocab[line],self.num_steps,self.vocab['<pad>']) for line in lines])
    def __getitem__(self,idx):
        return (self.premises[idx],self.hypotheses[idx]),self.labels[idx]
    def __len__(self):
        return len(self.premises)
#@save
def load_data_snli(batch_size,num_steps=50):
    num_workers = d2l.get_dataloader_workers()
    data_dir = d2l.download_extract('SNLI')
    train_data = read_snli(data_dir,True)
    test_data = read_snli(data_dir,False)
    train_set = SNLIDataset(train_data,num_steps)
    test_set = SNLIDataset(test_data,num_steps,train_set.vocab)
    train_iter = torch.utils.data.DataLoader(train_set,batch_size,shuffle=True,num_workers=num_workers)
    test_iter = torch.utils.data.DataLoader(test_set,batch_size,shuffle=False,num_workers=num_workers)
    return train_iter,test_iter,train_set.vocab

