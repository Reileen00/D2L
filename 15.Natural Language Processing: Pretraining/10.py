import torch 
from torch import nn 
from d2l import torch as d2l

def _get_batch_loss_bert(net,loss,vocab_size,tokens_X,segments_X,valid_lens_x,pred_positions_X,mlm_weights_X,mlm_Y,nsp_y):
    _,mlm_Y_hat,nsp_Y_hat = net(tokens_X,segments_X,valid_lens_x.reshape(-1),pred_positions_X)
    mlm_l = loss(mlm_Y_hat.reshape(-1,vocab_size),mlm_Y.reshape(-1))*\
    mlm_weights_X.reshape(-1,1)
    mlm_l = mlm_l.sum()/(mlm_weights_X.sum() + 1e-8)
    nsp_l = loss(nsp_Y_hat,nsp_y)
    l=min_l+nsp_l
    return mlm_l,nsp_l,l 

def train_bert(train_iter,net,loss,vocab_size,devices,num_steps):
    net(*next(iter(train_iter))[:4])
    net = nn.DataParallel(net,device_ids=devices).to(devices[0])
    trainer = torch.optim.Adam(net.parameters(),lr=0.01)
    step,timer = 0,d2l.Timer()
    animator = d2l.Animator(xlable='step',ylabel='loss',xlim=[1,num_steps],legend=['mlm','nsp'])
    metric = d2l.Accumulator()
    num_steps_reached=False
    while step < num_steps and not num_steps_reached:
        for tokens_X,segments_X,valid_lens_x,pred_positions_X,mlm_weights_X,mlm_Y,nsp_y in train_iter:
            tokens_X = tokens_X.to(devices[0])
            segments_X = segments_X.to(devices[0])
            valid_lens_x=valid_lens_x.to(devices[0])
            pred_positions_X=pred_positions_X.to(devices[0])
            mlm_weights_X=mlm_weights_X.to(devices[0])
            mlm_Y,nsp_y = mlm_Y.to(devices[0]),nsp_y.to(devices[0])
            trainer.zero_grad()
            timer.start()
            mlm_l,nsp_l,l=_get_batch_loss_bert(
                net,loss,vocab_size,tokens_X,segments_X,valid_lens_x.pred_positions_X,mlm_weights_X,mlm_Y,nsp_y )
            l.backward()
            trainer.step()
            metric.add(mlm_l,nsp_l,tokens_X.shape[0],1)
            timer.stop()
            animator.add(step+1,(metric[0]/metric[3],metric[1]/metric[3]))
            step+=1
            if step==num_steps:
                num_steps_reached=True
                break