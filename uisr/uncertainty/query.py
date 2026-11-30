import numpy as np
from ..posterior.gp_posterior import TrainData
def query_from_train(data):
    if not isinstance(data,TrainData) or data.role!='Train':raise ValueError('Train-only Query')
    q=np.unique(data.X,axis=0);q.setflags(write=False)
    return q
