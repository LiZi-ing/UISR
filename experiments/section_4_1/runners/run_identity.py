"""Section4.1 output identity and containment; no search implementation."""
import csv,json,hashlib
from pathlib import Path
WORK=Path(__file__).resolve().parents[1]
def sha_object(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def search_identity(resolved,pareto):
    if pareto not in ['P0','P1']:raise ValueError('Pareto enum')
    row=resolved['resource_identity']
    if row['dataset'] not in ['F1_LINEAR','F2_INTERACTION']:raise ValueError('Dataset enum')
    sigma={0.002:'S002',0.005:'S005',0.01:'S010'}[float(row['sigma'])]
    seed=int(row['search_seed'])
    if seed not in [7,27,47,57,67,77] or row['replicate'] not in ['R01','R02','R03']:raise ValueError('Run enum')
    # Selection is intentionally excluded from search identity.
    settings={k:v for k,v in resolved['settings'].items() if k not in ['selection','pool_policy']}
    identity=dict(protocol=resolved['protocol_id'],method=settings['method'],pareto=pareto,settings=settings,resources={k:v['sha256'] for k,v in resolved['resources'].items()},seed=seed)
    base='__'.join([row['dataset'],sigma,row['replicate'],f'SEED{seed:03}',settings['method'],pareto,resolved['protocol_id'],sha_object(identity)[:16]])
    return resolved['campaign_id']+'__'+base if resolved.get('campaign_id') else base

def with_campaign(resolved,campaign_id):
    if campaign_id is None:return resolved
    authorization=json.loads((WORK/'manifests/UISR_SELECTION_B_V1/RUN_AUTHORIZATION.json').read_text(encoding='utf8'))
    if campaign_id!=authorization.get('campaign_id') or campaign_id!='SECTION_4_1_V1_FORMAL_216':raise ValueError('Unapproved campaign identity')
    result=dict(resolved);result['parent_development_search_id']=search_identity(resolved,resolved['variant_id'].split('::')[2]);result['campaign_id']=campaign_id
    result.pop('config_sha256',None);result['config_sha256']=sha_object(result)
    return result
def selection_identity(search_id,pool_sha,selector,scoring_sha):
    if selector not in ['MSE','BIC'] or len(pool_sha)!=64 or len(scoring_sha)!=64:raise ValueError('Selection binding')
    return search_id+'__'+selector+'__'+sha_object([pool_sha,scoring_sha])[:16]
def reserve(search_id):
    if Path(search_id).name!=search_id or '/' in search_id or '\\' in search_id:raise ValueError('Invalid ID')
    p=(WORK/'results'/search_id).resolve()
    if not p.is_relative_to((WORK/'results').resolve()):raise ValueError('Outside results')
    p.mkdir(parents=True,exist_ok=False);return p
def export_paired(pool,scored,search_id,output,*,admission_policy='CONVERGED_ONLY',pool_certificate=None,bic_ranking=None,allowed_root=None,result_sink=None):
    """Rank one converged pool's SAME saved fits; never invoke GP or refitting."""
    if admission_policy=='FIXED_BUDGET_V1':
        from uisr.integration.fixed_budget import verify_pool_certificate
        verify_pool_certificate(pool,pool_certificate)
    elif admission_policy!='CONVERGED_ONLY' or pool.get('stop_reason')!='CONVERGED':raise ValueError('BIC_NOT_RUN: not converged')
    ids={x['candidate_id'] for x in pool['candidates']}
    if any(x['candidate_id'] not in ids for x in scored):raise ValueError('Foreign candidate')
    if len({x['candidate_id'] for x in scored})!=len(scored) or not scored:raise ValueError('Invalid scored pool')
    # The production selector owns BIC ties (BIC, original_ast, candidate_id).
    # Export that exact ranking rather than maintaining a second tie rule.
    by_id={x['candidate_id']:x for x in scored}
    if (bic_ranking is None or len(bic_ranking)!=len(scored)
            or len(set(bic_ranking))!=len(bic_ranking) or set(bic_ranking)!=set(by_id)):
        raise ValueError('Complete production BIC ranking required')
    bic_rows=[by_id[cid] for cid in bic_ranking]
    if any(a['BIC']>b['BIC'] for a,b in zip(bic_rows,bic_rows[1:])):
        raise ValueError('Production BIC ranking is not score ordered')
    p=Path(output).resolve()
    root = (WORK/'results').resolve() if allowed_root is None else Path(allowed_root).resolve()
    if not p.is_relative_to(root):raise ValueError('Outside results')
    poolsha=sha_object(pool);scoresh=sha_object(scored)
    if result_sink is None:p.mkdir(parents=True,exist_ok=False)
    for selector in ['MSE','BIC']:
        rows=bic_rows if selector=='BIC' else sorted(scored,key=lambda x:(x['MSE'],x['candidate_id']))
        result=dict(search_id=search_id,selection_id=selection_identity(search_id,poolsha,selector,scoresh),pool_sha256=poolsha,scoring_sha256=scoresh,selector=selector,refit_policy='Same saved Train weighted fits for both selectors; no second fit',ranking=rows)
        if result_sink is not None:result_sink('paired/'+selector+'.json',result)
        else:(p/(selector+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
