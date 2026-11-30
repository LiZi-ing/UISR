import numpy as np
from scipy.optimize import least_squares
from ..posterior.gp_posterior import TrainData
from .parameter_registry import ParameterRegistry
from .gaussian_likelihood import gaussian_likelihood

def fit_and_score(candidate_id,registry,data,noise,*,rank_rtol,max_nfev=1000):
    if not isinstance(data,TrainData) or data.role!='Train':raise ValueError('Train-only BIC')
    if not isinstance(registry,ParameterRegistry):return {'status':'BLOCKED','candidate_id':candidate_id,'reason':'UNKNOWN_PARAMETER_IDENTITY'}
    if not np.isfinite(rank_rtol) or rank_rtol<=0:raise ValueError('Explicit positive numerical rank tolerance required')
    u=noise.standard_deviations(len(data.y));initial=np.array([p.initial for p in registry.free],np.float64)
    def residual(theta):return (data.y-registry.evaluate(data.X,theta))/u
    if len(initial):
        fitted=least_squares(residual,initial,bounds=([p.lower for p in registry.free],[p.upper for p in registry.free]),max_nfev=max_nfev)
        theta=fitted.x;jac=fitted.jac;success=bool(fitted.success);message=fitted.message;nfev=fitted.nfev
        singular=np.linalg.svd(jac,compute_uv=False);threshold=rank_rtol*singular[0] if len(singular) else 0.
        rank=int(np.sum(singular>threshold))
    else:theta=initial;rank=0;singular=np.array([]);threshold=0.;success=True;message='No free parameters';nfev=1
    p=len(registry.free)
    base={'candidate_id':candidate_id,'template':registry.template,'structure':registry.structure,'parameters':{k:float(v) for k,v in registry.values(theta).items()},'p_free':p,'jacobian_rank':rank,'rank_rtol':rank_rtol,'rank_threshold':float(threshold),'singular_values':singular.tolist(),'optimizer_success':success,'optimizer_message':str(message),'nfev':nfev,'identifiability_scope':'local numerical Jacobian rank at fitted parameters; not global identifiability proof'}
    if not success:return dict(base,status='FAIL',reason='Optimizer did not converge')
    if rank!=p:return dict(base,status='FAIL',reason='UNIDENTIFIABLE',BIC=None)
    e=data.y-registry.evaluate(data.X,theta);minus2=gaussian_likelihood(e,noise);bic=minus2+p*np.log(len(e))
    return dict(base,status='PASS',N=len(e),minus2logL=minus2,BIC=float(bic),expression=registry.expression(theta),parameter_penalty=float(p*np.log(len(e))),fixed_structure=True)

def select(candidates,data,noise,*,rank_rtol):
    ids=[c[0] for c in candidates]
    if len(ids)!=len(set(ids)):raise ValueError('Unique explicit candidate IDs required')
    rows=[]
    for cid,registry in candidates:
        try:rows.append(fit_and_score(cid,registry,data,noise,rank_rtol=rank_rtol))
        except (ValueError,np.linalg.LinAlgError) as e:rows.append({'candidate_id':cid,'status':'FAIL','reason':str(e)})
    good=sorted([r for r in rows if r['status']=='PASS'],key=lambda r:(r['BIC'],r['structure'],r['candidate_id']))
    if not good:return {'status':'BLOCKED' if any(r['status']=='BLOCKED' for r in rows) else 'FAIL','candidates':rows}
    return {'status':'PASS','selected':good[0],'ranking':good,'candidates':rows,'output_parameters':'Exactly the fitted parameters whose likelihood was ranked; no second refit','tie_rule':'exact BIC then AST structure then explicit candidate ID'}
