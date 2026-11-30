import numpy as np
from scipy.linalg import cho_factor,cho_solve
from .helmert import helmert_contrast
class DM2:
    def __init__(self,mean,covariance,lambda_rel,*,jitter=0.,basis=None):
        self.mean=np.asarray(mean,np.float64).copy();s=np.asarray(covariance,np.float64).copy();m=len(self.mean)
        if self.mean.shape!=(m,) or s.shape!=(m,m) or not np.all(np.isfinite(s)) or not np.all(np.isfinite(self.mean)):raise ValueError('Invalid posterior')
        if not np.allclose(s,s.T,rtol=0,atol=1e-12) or np.linalg.eigvalsh(s).min() < -1e-12:raise ValueError('Invalid covariance')
        self.H=helmert_contrast(m) if basis is None else np.asarray(basis,np.float64).copy()
        if self.H.shape!=(m-1,m) or not np.allclose(self.H@self.H.T,np.eye(m-1),rtol=0,atol=1e-12) or not np.allclose(self.H@np.ones(m),0,atol=1e-12):raise ValueError('Invalid contrast basis')
        if not np.isfinite(lambda_rel) or lambda_rel<0 or not np.isfinite(jitter) or jitter<0:raise ValueError('Invalid regularization')
        self.C=self.H@s@self.H.T;self.scale=float(np.trace(self.C)/(m-1))
        self.lambda_abs=float(lambda_rel)*self.scale;self.jitter=float(jitter)
        if self.scale<0:raise ValueError('Negative covariance scale')
        self.factor=cho_factor(self.C+(self.lambda_abs+self.jitter)*np.eye(m-1),lower=True)
    def score(self,prediction):
        f=np.asarray(prediction,np.float64)
        if f.shape!=self.mean.shape or not np.all(np.isfinite(f)):raise ValueError('Invalid candidate prediction')
        r=self.H@(f-self.mean);return float(r@cho_solve(self.factor,r))
