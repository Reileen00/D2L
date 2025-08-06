import logging
from d2l import torch as d2l

from syne_tune import StoppingCriterion,Tuner
from syne_tune.backend.python_backend import PythonBackend
from syne_tune.config_space import loguniform,randint
from syne_tune.experiments import load_experiment
from syne_tune.optimizer.baselines import RandomSearch

def hpo_objective_lenet_synetune(learning_rate,batch_size,max_epochs):
    from syne_tune import Reporter
    from d2l import torch as d2l

    model = d2l.LeNet(lr=learning_rate,num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=1,num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]],d2l.init_cnn)
    report = Reporter()
    for epoch in range(1,max_epochs+1):
        if epoch==1:
            trainer.fit(model=model,data=data)
        else:
            trainer.fit_epoch()
        validation_error = trainer.validation_error().cpu().detach().numpy()
        report(epoch=epoch,validation_error=float(validation_error))