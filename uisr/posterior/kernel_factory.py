from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class Kernel:
    name: str
    amplitude: float
    length_scale: tuple
    def __post_init__(self):
        if self.name not in ('RBF','MATERN32'):raise ValueError('Unknown kernel; no fallback')
        if not np.isfinite(self.amplitude) or self.amplitude<=0:raise ValueError('Invalid amplitude (variance)')
        if not len(self.length_scale) or not np.all(np.isfinite(self.length_scale)) or np.any(np.asarray(self.length_scale)<=0):raise ValueError('Invalid length scales')
    def __call__(self,a,b):
        a,b=np.asarray(a,np.float64),np.asarray(b,np.float64)
        if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or len(self.length_scale) not in (1,a.shape[1]):raise ValueError('Kernel dimensions disagree')
        q=np.sum(((a[:,None,:]-b[None,:,:])/np.asarray(self.length_scale))**2,axis=-1)
        if self.name=='RBF':return self.amplitude*np.exp(-q/2)
        d=np.sqrt(3*q);return self.amplitude*(1+d)*np.exp(-d)
class RBFKernel(Kernel):
    pass
class Matern32Kernel(Kernel):
    nu=1.5
def kernel_factory(name,amplitude,length_scale):
    if name not in ('RBF','MATERN32'):raise ValueError('Unknown kernel; no fallback')
    return (RBFKernel if name=='RBF' else Matern32Kernel)(name,float(amplitude),tuple(length_scale))
