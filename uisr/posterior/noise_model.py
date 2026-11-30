from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class NoiseModel:
    mode: str
    sigma: object=None
    u_mu: object=None
    def standard_deviations(self,n):
        if self.mode=='known_homoscedastic' and self.u_mu is None and np.ndim(self.sigma)==0 and self.sigma is not None:
            u=np.full(n,float(self.sigma),dtype=np.float64)
        elif self.mode=='known_heteroscedastic' and self.sigma is None:
            u=np.asarray(self.u_mu,dtype=np.float64).copy()
            if u.shape!=(n,):raise ValueError('Per-row uncertainty required')
        else:raise ValueError('Explicit independent noise mode required')
        if not np.all(np.isfinite(u)) or np.any(u<=0):raise ValueError('Known SDs must be finite positive')
        return u
