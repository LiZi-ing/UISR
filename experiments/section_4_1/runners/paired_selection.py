"""Export the same scored parameter set twice; never run GP or refit."""
import ast,json,hashlib
from pathlib import Path
import numpy as np
from uisr.selection.safe_ast_evaluator import evaluate_ast
try:
    from .run_identity import export_paired,sha_object
except ImportError:  # Existing direct-script entry points.
    from run_identity import export_paired,sha_object

def export(pool,selection,training_X,training_y,search_id,mode,config_sha,output,*,allowed_root=None,result_sink=None):
    if mode not in ['P0','P1']:raise ValueError('Mode required')
    fixed=selection.get('admission_policy')=='FIXED_BUDGET_V1'
    if fixed:
        from uisr.integration.fixed_budget import verify_pool_certificate
        verify_pool_certificate(pool,selection.get('pool_certificate'))
    if (pool.get('stop_reason')!='CONVERGED' and not fixed) or selection.get('status')!='PASS':raise ValueError('Admitted eligible scored pool required')
    if len(config_sha)!=64:raise ValueError('Configuration SHA required')
    if selection['training']['Train_SHA256']!=pool['Train_SHA256']:raise ValueError('Train identity mismatch')
    if selection['training']['GP_resource_identity']!=pool['GP_resource_identity']:raise ValueError('GP identity mismatch')
    ids={x['candidate_id'] for x in pool['candidates']};rows=[]
    for c in selection['candidates']:
        if c['candidate_id'] not in ids:raise ValueError('Foreign candidate')
        if c['status']!='PASS':continue
        b=c['selected_branch'];X=np.asarray(training_X);y=np.asarray(training_y).reshape(-1)
        pred=np.broadcast_to(evaluate_ast(ast.parse(b['expression'],mode='eval'),{'x0':X[:,0],'x1':X[:,1]}),y.shape)
        row=dict(candidate_id=c['candidate_id'],original_parameters=c.get('original_initial_parameters'),parameters=b['fitted_parameters'],expression=b['expression'],MSE=float(np.mean((y-pred)**2)),log_likelihood=b['log_likelihood'],BIC=b['BIC'],Train_SHA256=pool['Train_SHA256'],GP_resource_identity=pool['GP_resource_identity'],config_sha256=config_sha,mode=mode,k=c['parameter_count'])
        if not np.all(np.isfinite([row['MSE'],row['log_likelihood'],row['BIC']])):raise ValueError('Nonfinite scores')
        rows.append(row)
    options = {} if allowed_root is None and result_sink is None else dict(allowed_root=allowed_root,result_sink=result_sink)
    export_paired(pool,rows,search_id,output,admission_policy='FIXED_BUDGET_V1' if fixed else 'CONVERGED_ONLY',pool_certificate=selection.get('pool_certificate'),bic_ranking=selection['ranking'],**options)
