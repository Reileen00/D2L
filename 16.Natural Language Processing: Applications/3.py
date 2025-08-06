import torch
from torch import nn
from d2l import torch as d2l

batch_size=64
train_iter,test_iter,vocab = d2l.load_data_imdb(batch_size)

def corr1d(X,K):
    w = K.shape[0]
    Y = torch.zeros((X.shape[0] -w +1))
    for i in range(Y.shape[0]):
        Y[i] = (X[ i : i + w ]* K).sum()

    return Y

def corr1d_multi_in(X,K):
    return sum(corr1d(x,k) for x,k in zip(X,K))

class TextCNN(nn.Module):
    def __init__(self,vocab_size,embed_size,kernel_sizes,num_channels,**kwargs):
        super(TextCNN,self).__init__(**kwargs)
        self.embedding = nn.Embedding(vocab_size,embed_size)
        self.constant_embedding = nn.Embedding(vocab_size,embed_size)
        self.dropout = nn.Dropout(0.5)
        self.decoder = nn.Linear(sum(num_channels),2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.relu = nn.ReLU()
        self.convs = nn.ModuleList()

        for c,k in zip(num_channels,kernel_sizes):
            self.convs.append(nn.Conv1d(2*embed_size,c,k))
    def forward(self,inputs):
        embeddings = torch.cat((self.embedding(inputs),slef.constant_embedding(inputs)),dim=2)
        embeddings = embeddings.permute(0,2,1)
        encoding = torch.cat([
            torch.squeeze(self.relu(self.pool(conv(embeddings))),dim=-1)
            for conv in self.convs],dim=1)
        outputs = self.decoder(self.dropout(encoding))
        return outputs

embed_size,kernel_sizes,nums_channels = 100,[3,4,5],[100,100,100]
devices = d2l.try_all_gpus()
net = TextCNN(len(vocab),embed_size,kernel_sizes,nums_channels)

def init_weights(module):
    if type(module) in (nn.Linear,nn.Conv1d):
        nn.init.xavier_uniform_(module.weight)
net.apply(init_weights)