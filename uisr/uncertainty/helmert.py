import numpy as np
from scipy.linalg import helmert
def helmert_contrast(m):
    if type(m) is not int or m<2:raise ValueError('M>=2 required')
    return np.asarray(helmert(m,full=False),dtype=np.float64)
