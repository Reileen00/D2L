import torch
from torch import nn
from d2l import torch as d2l

batch_size=64
train_iter,test_iter,vocab = d2l.load_data_imdb(batch_size)

class BiRNN(nn.Module):
    def __init__(self,vocab_size,embed_size,num_hiddens,num_layers,**kwargs):
        super(BiRNN,self).__init__(**kwargs)
        self.embedding = nn.Embedding(vocab_size,embed_size)
        self.encoder = nn.LSTM(embed_size,num_hiddens,num_layers=num_layers,bidirectional=True)
        self.decoder = nn.Linear(4*num_hiddens,2)
    def forward(self,inputs):
        embeddings = self.embedding(inputs.T)
        self.encoder.flatten_parameters()
        outputs,_=self.encoder(embeddings)
        encoding = torch.cat((outputs[0],outputs[-1]),dim=1)
        outs = self.decoder(encoding)
        return outs
    
embed_size,num_hiddens,num_layers,devices = 100,100,2,d2l.try_all_gpus()
net = BiRNN(len(vocab),embed_size,num_hiddens,num_layers)

def init_weights(module):
    if type(module)==nn.Linear:
        nn.init.xavier_uniform_(module.weight)
    if type(module)==nn.LSTM:
        for param in module._flat_weights_names:
            if "weight " in params:
                nn.init.xavier_uniform_(module._parameters[param])
net.apply(init_weights)

#@save
def predict_sentiment(net,vocab,sequence):
    sequence = torch.tensor(vocab[sequence.split()],device=d2l.try_gpu())
    label = torch.argmax(net(sequence.reshape(1,-1)),dim=1)
    return 'positive' if label == 1 else 'negative'