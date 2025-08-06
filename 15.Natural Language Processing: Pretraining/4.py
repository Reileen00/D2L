import math
import torch
from torch import nn
from d2l import torch as d2l

batch_size,max_window_size,num_noise_words=512,5,5
data_iter,vocab = d2l.load_data_ptb(batch_size,max_window_size,num_noise_words)

embed = nn.Embedding(num_embeddings=20,embedding_dim=4)

def skip_gram(center,contexts_and_negatives,embed_v,embed_u):
    v = embed_v(center)
    u = embed_u(contexts_and_negatives)
    pred = torch.bmm(v,u.permute(0,2,1))
    return pred

skip_gram(torch.ones((2,1),dtype = torch.long) , torch.ones((2,4),dtype=torch.long),embed,embed).shape

class SigmoidBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self,inputs,target,mask=None):
        one = nn.functional.binary_cross_entropy_with_logits(
            inputs,target,weight=mask,reduction="none"
        )
        return out.mean(dim=1)
loss = SigmoidBCELoss()

def sigmd(x):
    return -math.log(1/(1+math.exp(-x)))

embed_size=100
net=nn.Sequential(nn.Embedding(num_embeddings=len(vocab),embedding_dim=embed_size),
                    nn.Embedding(num_embeddings=len(vocab),embedding_dim=embed_size))

def train(net,data_iter,num_epochs,device=d2l.try_gpu()):
    def init_weights(module):
        if type(module) == nn.Embedding:
            nn.init.xavier_uniform_(module.weight)
    net.apply(init_weights)
    net = net.to(device)

    optimizer = torch.optim.Adam(net.parameters(),lr=lr)
    animator = d2l.Animator(xlabel='epoch',ylabel='loss',xlim=[1,num_epochs])
    metric = d2l.Accumulator(2)
    for epoch in range(num_epochs):
        timer,num_batches = d2l.Timer(),len(data_iter)
        for i,batch in enumerate(data_iter):
            optimizer.zero_grad()
            center,context_negative,mask,label=[
                data.to(device) for data in batch]
            pred = skip_gram(center,context_negative,net[0],net[1])
            l = (loss(pred.reshape(label.shape).float(),label.float(),mask)/mask.sum(axis=1)*mask.shape[1])
            l.sum().backward()
            optimizer.step()
            metric.add(l.sum(),l.numel())
            if (i+1)%(num_batches//5)==0 or i==num_batches -1:
                animator.add(epoch+(i+1)/num_batches,(metric[0]/metric[1],))

def get_similar_tokens(query_token,k,embed):
    W = embed.weight.data
    x = W[vocab[query_token]]
    cos = torch.mv(W,x)/torch.sqrt(torch.sum(W*W,dim=1)*torch.sum(x*x)+1e-9)
    topk = torch.topk(cos,k=k+1)[1].cpu().numpy().astype('int32')
    
get_similar_tokens('chip',3,net[0])