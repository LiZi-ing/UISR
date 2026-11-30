import numpy as np
def gaussian_likelihood(residual,noise):
    e=np.asarray(residual,np.float64)
    if e.ndim!=1 or len(e)<2 or not np.all(np.isfinite(e)):raise ValueError('Invalid residuals')
    u=noise.standard_deviations(len(e))
    value=float(np.sum((e/u)**2+np.log(2*np.pi)+2*np.log(u)))
    if not np.isfinite(value):raise ValueError('Nonfinite likelihood')
    return value
