from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from .kernel_factory import Kernel
@dataclass(frozen=True)
class TrainData:
    X: object
    y: object
    role: str='Train'
    def __post_init__(self):
        if self.role!='Train':raise ValueError('Only Train accepted')
        x,y=np.asarray(self.X,np.float64).copy(),np.asarray(self.y,np.float64).copy()
        if x.ndim!=2 or y.shape!=(len(x),) or len(x)<2 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):raise ValueError('Invalid Train arrays')
        x.setflags(write=False);y.setflags(write=False)
        object.__setattr__(self,'X',x);object.__setattr__(self,'y',y)
class GPPosterior:
    def __init__(self,kernel,noise,normalization,*,jitter=0.):
        if not isinstance(kernel,Kernel):raise TypeError('Registered actual kernel object required')
        if normalization not in ('none','train_standard','train_median','train_median_then_standard'):raise ValueError('Explicit normalization required')
        if not np.isfinite(jitter) or jitter<0:raise ValueError('Invalid numerical jitter')
        self.kernel,self.noise,self.normalization,self.jitter=kernel,noise,normalization,float(jitter)
    def fit(self,data):
        if not isinstance(data,TrainData) or data.role!='Train':raise ValueError('TrainData required')
        self.training=data
        self.reference=np.median(data.X,axis=0) if self.normalization=='train_median_then_standard' else np.ones(data.X.shape[1])
        if np.any(self.reference==0):raise ValueError('Zero Train reference')
        x=data.X/self.reference
        self.center=np.mean(x,axis=0) if self.normalization in ('train_standard','train_median_then_standard') else np.zeros(x.shape[1])
        self.scale=np.std(x,axis=0) if self.normalization in ('train_standard','train_median_then_standard') else np.median(x,axis=0) if self.normalization=='train_median' else np.ones(x.shape[1])
        if self.normalization in ('train_standard','train_median_then_standard'):self.scale=np.where(self.scale==0,1.,self.scale)
        if np.any(self.scale==0):raise ValueError('Zero Train normalization scale')
        self.x=(x-self.center)/self.scale;self.u=self.noise.standard_deviations(len(x))
        self.factor=cho_factor(self.kernel(self.x,self.x)+np.diag(self.u**2)+self.jitter*np.eye(len(x)),lower=True)
        self.alpha=cho_solve(self.factor,data.y)
        self.actual_kernel_type=self.kernel.name
        return self
    def predict(self,query):
        q=np.asarray(query,np.float64)
        if q.ndim!=2 or q.shape[1]!=self.x.shape[1] or not np.all(np.isfinite(q)):raise ValueError('Invalid Query')
        z=(q/self.reference-self.center)/self.scale;k=self.kernel(z,self.x)
        mean=k@self.alpha;raw=self.kernel(z,z)-k@cho_solve(self.factor,k.T);cov=(raw+raw.T)/2
        eig=np.linalg.eigvalsh(cov)
        return {'mean':mean,'covariance':cov,'covariance_kind':'latent','actual_kernel':self.kernel,'actual_kernel_type':self.actual_kernel_type,'observation_noise_variance':self.u**2,'numerical_jitter':self.jitter,'covariance_min_eigenvalue':float(eig.min()),'symmetry_correction_max':float(np.max(np.abs(raw-cov))),'normalization_reference':self.reference.copy(),'normalization_center':self.center.copy(),'normalization_scale':self.scale.copy(),'hyperparameter_selection':'fixed explicit kernel; no optimization or Validation/Test input'}


def material_condition_posterior(frame, template, *, progress=lambda value:None):
    """Approved condition-Train-only Matérn3/2 fit and exact80/110 digit export.

    Full fitted parameters are never used as priors. Optimization is the
    approved sklearn LML/ARD contract; posterior arithmetic uses mpmath at the
    two approved precisions. Query consists only of these ordered Train rows.
    """
    import mpmath
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel,Matern
    from sklearn.preprocessing import StandardScaler
    raw=frame[['T_mN','v_mm_s']].to_numpy(dtype=np.float64)
    y=frame['mu_target'].to_numpy(dtype=np.float64);u=frame['u_mu'].to_numpy(dtype=np.float64)
    reference=np.median(raw,axis=0);query=raw/reference
    scaler=StandardScaler().fit(query);z=scaler.transform(query)
    kernel=ConstantKernel(max(float(np.var(y)),1e-3),(1e-6,1000.))*Matern([1.,1.],(.01,1000.),nu=1.5)
    gp=GaussianProcessRegressor(kernel=kernel,alpha=u*u,normalize_y=False,optimizer='fmin_l_bfgs_b',n_restarts_optimizer=0)
    gp.fit(z,y);variance=float(gp.kernel_.k1.constant_value);lengths=np.array(gp.kernel_.k2.length_scale)
    progress('TRAIN_ONLY_LML_FIT_COMPLETE')
    def encoded(matrix):
        return dict(__MP_MATRIX_V1__=True,rows=matrix.rows,cols=matrix.cols,data=[v._mpf_ for v in matrix])
    matrices={};checks={}
    for digits,prefix in [(80,''),(110,'reference_')]:
        ctx=mpmath.mp.clone();ctx.dps=digits;n=len(y)
        zz=[[ctx.mpf(float(v)) for v in row] for row in z]
        amp=ctx.mpf(variance);ls=[ctx.mpf(float(v)) for v in lengths];sqrt3=ctx.sqrt(3)
        A=ctx.matrix(n,n);D=[ctx.mpf(float(v)) for v in u*u]
        for i in range(n):
            for j in range(i+1):
                distance=ctx.sqrt(sum(((zz[i][k]-zz[j][k])/ls[k])**2 for k in range(2)))
                v=amp*(1+sqrt3*distance)*ctx.exp(-sqrt3*distance)
                A[i,j]=A[j,i]=v
            A[i,i]+=D[i]
        train_factor=ctx.cholesky(A);inv=ctx.inverse(A)
        # Query=Train: K=A-D, so m=y-D A^-1 y and Sigma=D-D A^-1 D.
        # This is the unchanged latent Gaussian posterior, not a noise model approximation.
        yy=ctx.matrix([ctx.mpf(float(v)) for v in y]);alpha=inv*yy
        mean=ctx.matrix([yy[i]-D[i]*alpha[i] for i in range(n)])
        covariance=ctx.matrix(n,n)
        for i in range(n):
            for j in range(n):covariance[i,j]=(D[i] if i==j else 0)-D[i]*inv[i,j]*D[j]
        H=ctx.matrix(n-1,n)
        for i in range(n-1):
            a=1/ctx.sqrt((i+1)*(i+2))
            for j in range(i+1):H[i,j]=a
            H[i,i+1]=-(i+1)*a
        # Prefix sums form exactly H Sigma H.T in O(n²), preserving precision.
        sums=ctx.matrix(n+1,n+1)
        for i in range(n):
            for j in range(n):sums[i+1,j+1]=covariance[i,j]+sums[i,j+1]+sums[i+1,j]-sums[i,j]
        C=ctx.matrix(n-1,n-1)
        for i in range(n-1):
            a,b=H[i,0],H[i,i+1]
            for j in range(n-1):
                d,e=H[j,0],H[j,j+1]
                C[i,j]=a*d*sums[i+1,j+1]+b*d*(sums[i+2,j+1]-sums[i+1,j+1])+a*e*(sums[i+1,j+2]-sums[i+1,j+1])+b*e*covariance[i+1,j+1]
        C=(C+C.T)/2;factor=ctx.cholesky(C)
        for name,value in dict(mean=mean,covariance=covariance,H=H,T=C,L=factor,A=A,Ltrain=train_factor).items():
            matrices[prefix+name]=encoded(value)
        if not prefix:matrices['matrix']=matrices['T']
        residual=max(abs(v) for v in A*alpha-yy)
        checks[str(digits)]={'linear_solve_max_abs_residual':str(residual),'contrast_cholesky':'PASS'}
        progress(str(digits)+'_DIGIT_POSTERIOR_COMPLETE')
    # Retain the accepted scalar numerical acceptance tolerances, not Full arrays.
    metadata={k:v for k,v in template['distance_metadata'].items() if isinstance(v,(str,int,float,bool))}
    metadata.update(actual_lambda='0.0',query_count=len(y),rank=len(y)-1,precision_digits=80,reference_precision_digits=110)
    cache=dict(kernel_type='MATERN32',precision=80,reference_precision=110,query=query,
        frozen=dict(X=query,y=y,alpha=u*u,query=query,amplitude=variance,length_scales=lengths,
                    scaler_mean=scaler.mean_,scaler_scale=scaler.scale_),
        _matrices=matrices,actual_jitter='0.0',jitter_decimal='0.0',distance_metadata=metadata,
        fit_metadata=dict(optimizer='L-BFGS-B',random_restarts=0,normalize_y=False,condition_Train_only=True,
                          learned_kernel=str(gp.kernel_),precision_checks=checks))
    normalization=dict(median_reference=reference.tolist(),center=scaler.mean_.tolist(),scale=scaler.scale_.tolist())
    return cache,normalization
