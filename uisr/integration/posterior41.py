from pathlib import Path
import hashlib,json
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class BoundPosterior41:
    def __init__(self,root,run_id,expected_train_sha256):
        root=Path(root);base=root/'diagnostics/R04_2C_2D'
        manifest=json.loads((base/'SCIENTIFIC_CONFIG_MANIFEST.json').read_text())
        comparison=json.loads((base/'GP_POSTERIOR_COMPARISON.json').read_text())
        cfg=next(v for v in manifest['41_records'] if v['run_id']==run_id)
        result=next(v for v in comparison['records'] if v.get('run_id')==run_id)
        unsigned={k:v for k,v in cfg.items() if k!='config_sha256'}
        assert hashlib.sha256(json.dumps(unsigned,sort_keys=True,separators=(',',':')).encode()).hexdigest()==cfg['config_sha256']
        if cfg['Train_SHA256']!=expected_train_sha256 or result['Train_SHA256']!=expected_train_sha256:raise ValueError('Train binding mismatch')
        if result['status']!='PASS' or result['config_sha256']!=cfg['config_sha256']:raise ValueError('Unverified posterior')
        if sha(cfg['Train_path'])!=expected_train_sha256:raise ValueError('Train source bytes changed')
        file=base/result['output_arrays']
        if sha(file)!=result['output_SHA256']:raise ValueError('Posterior array SHA mismatch')
        with np.load(file,allow_pickle=False) as a:
            arrays={k:np.array(a[k],copy=True,dtype=np.float64) for k in ['Train_raw','Train_y','query_raw','query_normalized','mean','covariance']}
        q=arrays['query_raw'];n=cfg['normalization'];z=(q-n['external_saved_StandardScaler_mean'])/n['external_saved_StandardScaler_scale']
        if not np.array_equal(q,np.asarray(cfg['query'])) or not np.array_equal(z,arrays['query_normalized']):raise ValueError('Query/normalization mismatch')
        for a in arrays.values():a.setflags(write=False)
        self.arrays=arrays;self.config=cfg;self.query=q;self.mean=arrays['mean'];self.covariance=arrays['covariance']
        self.query_id=hashlib.sha256(np.asarray(q,dtype='<f8',order='C').tobytes()).hexdigest()
        self.resource_id=hashlib.sha256((result['output_SHA256']+cfg['config_sha256']+expected_train_sha256).encode()).hexdigest()
        self.binding={'run_id':run_id,'Train_SHA256':expected_train_sha256,'query_SHA256':self.query_id,'resource_id':self.resource_id,'array_path':str(file),'array_SHA256':result['output_SHA256'],'config_SHA256':cfg['config_sha256'],'kernel_class':'RBFKernel','variance_amplitude':cfg['amplitude_variance'],'ARD_lengths':cfg['length_scales'],'normalization':n,'Query_order':'exact saved order','mean_shape':list(self.mean.shape),'covariance_shape':list(self.covariance.shape)}
    @classmethod
    def from_computed(cls, gp, data, query, train_sha256):
        """Bind an actual existing GPPosterior result; no alternate GP math."""
        result = gp.predict(query)
        self = cls.__new__(cls)
        self.query = np.asarray(query, dtype=np.float64).copy()
        self.mean, self.covariance = result['mean'], result['covariance']
        self.arrays = {'Train_raw': data.X.copy(), 'Train_y': data.y.copy()}
        self.query_id = hashlib.sha256(self.query.tobytes()).hexdigest()
        covariance_sha = hashlib.sha256(self.covariance.tobytes()).hexdigest()
        metadata = dict(Train_SHA256=train_sha256, query_SHA256=self.query_id,
            covariance_SHA256=covariance_sha, mean_SHA256=hashlib.sha256(self.mean.tobytes()).hexdigest(),
            kernel=gp.kernel.name, amplitude_variance=gp.kernel.amplitude,
            length_scales=list(gp.kernel.length_scale), normalization=gp.normalization,
            center=gp.center.tolist(), scale=gp.scale.tolist(), reference=gp.reference.tolist(),
            u_SHA256=hashlib.sha256(gp.u.tobytes()).hexdigest(), jitter=gp.jitter)
        self.resource_id = hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
        self.binding = dict(metadata, resource_id=self.resource_id)
        return self

    def verify_fit_data(self,X,y):
        x=X.detach().cpu().numpy() if hasattr(X,'detach') else np.asarray(X)
        yy=y.detach().cpu().numpy() if hasattr(y,'detach') else np.asarray(y)
        if not np.array_equal(x,self.arrays['Train_raw'].astype(x.dtype)) or not np.array_equal(yy.reshape(-1),self.arrays['Train_y'].astype(yy.dtype)):raise ValueError('Search arrays do not match bound Train')
