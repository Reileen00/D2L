import time
from scipy import stats
from d2l import torch as d2l

class HPOSearcher(d2l.HyperParameters):
    def sample_configuration()->dict:
        raise NotImplementedError
    def update(self,config:dict,error:float,additional_info=None):
        pass

class RandomSearch(HPOSearcher):
    def __init__(self,config_space:dict,inital_config=None):
        self.save_hyperparameters()
    def sample_configuration(self)->dict:
        if self.inital_config is not None:
            result=self.inital_config
            self.inital_config=None
        else:
            result:{
                name:domain.rvs()
                for name,domain in self.config_space.items()
            }
        return result

class HPOScheduler(d2l.HyperParameters):
    def suggest(self)->dict:
        raise NotImplementedError
    def update(self,config:dict,error:float,info=None):
        raise NotImplementedError

class BasicScheduler(HPOScheduler):
    def __init__(self,searcher:HPOSearcher):
        self.save_hyperparameters()
    def suggest(self)->dict:
        return self.searcher.sample_configuration()
    def update(self,config:dict,error:float,info=None):
        self.searcher.update(config,error,additional_info=info)
    
class HPOTuner(d2l.HyperParameters):
    def __init__(self,scheduler:HPOScheduler,objetive:callable):
        self.save_hyperparameters()
        self.incumbent=None
        self.incumbent_error=None
        self.incumbent_trajectory=[]
        self.cumulative_runtime=[]
        self.current_runtime=0
        self.records=[]
    def run(self,number_of_trials):
        for i in range(number_of_trials):
            start_time=time.time()
            config=self.scheduler.suggest()
            error=self.objective(**config)
            error=float(error.cpu().detach().numpy())
            self.scheduler.update(config,error)
            runtime=time.time()-start_time
            self.bookkeeping(config,error,runtime)

@d2l.add_to_class(HPOTuner)
def bookkeeping(self,config:dict,error:float,runtime:float):
    self.records.append({"config":config,"error":error,"runtime":runtime})
    if self.incumbent is None or self.incumbent_error > error:
        self.incumbent = config
        self.incumbent_error = error
    self.incumbent_trajectory.append(self.incumbent_error)
    self.current_runtime +=runtime
    self.cumulative_runtime.append(self.current_runtime)
def hpo_objective_lenet(learning_rate,batch_size,max_epochs=10):
    model=d2l.LeNet(lr=learning_rate,num_classes=10)
    trainer=d2l.HPOTrainer(mx_epochs=max_epochs,num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]],d2l.init_cnn)
    trainer.fit(model=model,data=data)
    validation_error = trainer.validation_error()
    return validation_error