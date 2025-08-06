import torch
from torch import nn
from d2l import torch as d2l

def get_tokens_and_segments(tokens_a,tokens_b=None):
    tokens=['<cls>'] + tokens_a + ['<sep>']
    segments = [0]*(len(tokens_a)+2)
    if tokens_b is not None:
        tokens +=tokens_b+['<sep>']
        segments +=[1]*(len(tokens_b)+1)
    return tokens,segments

class BERTEncoder(nn.Module):
    def __init__(self,vocab_size,num_hiddens,ffn_num_hiddens,num_heads,num_blks,dropout,max_len=1000,**kwargs):
        super(BERTEncoder,self).__init__(**kwargs)
        self.token_embedding = nn.Embedding(vocab_size,num_hiddens)
        self.segment_embedding = nn.Embedding(2,num_hiddens)
        self.blks = nn.Sequential()
        for i in range(num_bikes):
            self.blks.add_module(f"{i}",d2l.TransformerEncoderBlock(
                num_hiddens,ffn_num_hiddens,num_heads,dropout,True))
        self.pos_embedding = nn.Parameter(torch.randn(1,max_len,num_hiddens))
    def forward(self,tokens,segments,valid_lens):
        X=self.token_embedding(tokens) + self.segment_embedding(segments)
        X = X + self.pos_embedding[;,X.shape[1],:]
        for blk in self.blks:
            X = blk(X,valid_lens)
        return X

#@save
class MaskLM(nn.Module):
    def __init__(self,vocab_size,num_hiddens,**kwargs):
        super(MaskLM,self).__init__(**kwargs)
        self.mlp = nn.Sequential(nn.LazyLinear(num_hiddens),nn.ReLU(),nn.LayerNorm(num_hiddens),nn.LazyLinear(vocab_size))
    def forward(self,X,pred_positions):
        num_pred_positions = pred_positions.shape[1]
        pred_positions = pred_positions.reshape(-1)
        batch_size = X.shape[0]
        batch_idx = torch.arange(0,batch_size)
        batch_idx = torch.repeat_interleave(batch_idx,num_pred_positions)
        masked_X = X[batch_idx,pred_positions]
        masked_X = masked_X.reshape((batch_size,num_pred_positions,-1))
        mlm_Y_hat = self.mlp(masked_X)
        return mlm_Y_hat
    
class NextSentencePred(nn.Module):
    def __init__(self,**kwargs):
        super(NextSentencePred,self).__init__(**kwrags)
        self.output = nn.LazyLinear(2)
    def forward(self,X):
        return self.output(X)

class BERTModel(nn.Module):
    def __init__(self,vocab_size,num_hiddens,ffn_num_hiddens,num_heads,num_blks,dropout,max_len=1000):
        super(BERTModel,self).__init__()
        self.encoder = BERTEncoder(vocab_size,num_hiddens,ffn_num_hiddens,num_heads,num_blks,dropout,max_len=max_len)
        self.hidden = nn.Sequential(nn.LazyLinear(num_hiddens),nn.Tanh())
        self.mlm = MaskLM(vocab_size,num_hiddens)
        self.nsp = NextSentencePred()
    def forward(self,tokens,segments,valid_lens=None,pred_positions=None):
        encoded_X = self.encoder(tokens,segments,valid_lens)
        if pred_positions is not None:
            mlm_Y_hat = self.mlm(encoded_X,pred_positions)
        else:
            mlm_Y_hat=None
        nsp_Y_hat = self.nsp(self.hidden(encoded_X[:,0,:]))
        return encoded_X,mlm_Y_hat,nsp_Y_hat