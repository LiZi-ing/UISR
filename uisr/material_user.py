"""User-data binding to the existing material GP and UISR production services."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import sqlite3
import subprocess
import sys
import traceback
import time

import numpy as np
import pandas as pd

from .resources import sha256, Resources


CONDITIONS = ('FULL','SAMPLE70','SAMPLE40','NOISE050','NOISE100','NOISE200')
COLUMNS = ['T_mN','v_mm_s','mu_target','u_mu']


def read_train(path, *, role='Train', columns=None, normalization='train_median'):
    """Use the same numerical CSV parser and column order as production."""
    if pd.__version__ != '1.5.3':
        raise ValueError('Material binding requires the frozen pandas1.5.3 parser')
    frame = pd.read_csv(path)
    if columns is not None:
        if len(columns)!=4 or len(set(columns))!=4 or any(c not in frame for c in columns):
            raise ValueError('Exactly two distinct input columns, target and uncertainty are required')
        frame=frame.loc[:,columns].copy();frame.columns=COLUMNS
    if role not in ('Train','Validation','Test') or list(frame) != COLUMNS or len(frame) < (2 if role=='Train' else 1):
        raise ValueError('Expected aligned material columns and enough rows for the explicit role')
    values = frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values[:,3] <= 0):
        raise ValueError('Finite real values and positive per-row u_mu required')
    if normalization not in ('none','train_median'):raise ValueError('Unknown input normalization')
    if role=='Train' and ((normalization=='train_median' and np.any(np.median(values[:,:2],axis=0)==0)) or np.any(np.std(values[:,:2],axis=0)==0)):
        raise ValueError('Each input needs variation; Train-median normalization also requires nonzero medians')
    return frame


def condition_train(frame, condition, data_index, data_seed):
    """Existing material_queue.generate_condition_resources data rules, verbatim RNG/quotas."""
    if condition not in CONDITIONS or data_index not in (0,1):
        raise ValueError('Unknown condition/data index')
    def quotas(counts,total):
        ideal=counts*total/counts.sum();q=np.floor(ideal).astype(int)
        for index in sorted(range(len(q)),key=lambda i:(-(ideal[i]-q[i]),i))[:total-int(q.sum())]:q[index]+=1
        return q
    levels=sorted(frame.v_mm_s.unique())
    groups=[np.flatnonzero(frame.v_mm_s.to_numpy()==v) for v in levels]
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([data_seed,data_index,0])))
    permutations=[rng.permutation(g) for g in groups];counts=np.array(list(map(len,groups)))
    q40=quotas(counts,int(.4*len(frame)))
    q70=q40+quotas(counts-q40,int(.7*len(frame))-int(q40.sum()))
    rows40=np.sort(np.concatenate([g[:n] for g,n in zip(permutations,q40)]))
    rows70=np.sort(np.concatenate([g[:n] for g,n in zip(permutations,q70)]))
    indices={'SAMPLE40':rows40,'SAMPLE70':rows70}.get(condition,np.arange(len(frame)))
    result=frame.iloc[indices].copy()
    noise_rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([data_seed,data_index,1])))
    z=noise_rng.standard_normal(len(frame))
    k={'NOISE050':.5,'NOISE100':1.,'NOISE200':2.}.get(condition)
    if k is not None:
        result['mu_target']=frame.mu_target+k*frame.u_mu*z
        result['u_mu']=frame.u_mu*np.sqrt(1+k*k)
    provenance=dict(condition=condition,original_row_indices=indices.tolist(),data_index=data_index,
        data_seed=data_seed,k=k,z=z.tolist() if k is not None else None,
        original_target=frame.mu_target.to_list(),original_u_mu=frame.u_mu.to_list(),
        independence_assumption='Added zero-mean Gaussian noise independent of original measurement uncertainty',
        uncertainty='sqrt(u_original**2+(k*u_original)**2); original u retained separately')
    return result,provenance


def prepare(train, out, repository, spec, *, condition, seed, data_index, validation=None):
    """Construct only this user Train posterior; no original material cache is read."""
    from .posterior.gp_posterior import material_condition_posterior
    from .posterior.material_cache import (MaterialDM2, load_material_train,
                                           read_data_pickle)
    source=Path(train).resolve(strict=True)
    frame=read_train(source)
    derived,provenance=condition_train(frame,condition,data_index,spec['data_seed'])
    train_path=out/'train.csv'
    if condition=='FULL':shutil.copyfile(source,train_path)
    else:
        with train_path.open('x',encoding='utf8',newline='') as stream:
            derived.to_csv(stream,index=False,float_format='%.17g')
    derived=read_train(train_path)
    cache,normalization=material_condition_posterior(derived,
        {'distance_metadata':spec['distance_metadata']},progress=lambda s:print(s,flush=True))
    train_sha=sha256(train_path)
    query_sha=hashlib.sha256(cache['query'].tobytes(order='C')).hexdigest()
    cache['user_data_binding']=dict(source_train_sha256=sha256(source),Train_SHA256=train_sha,
        query_sha256=query_sha,condition=condition,normalization=normalization,
        source_identity='USER_SUPPLIED_NOT_PAPER_MATERIAL',provenance=provenance)
    cache_path=out/'posterior.pkl'
    with cache_path.open('xb') as stream:pickle.dump(cache,stream,protocol=5)
    cache=read_data_pickle(cache_path,sha256(cache_path))
    training=load_material_train(train_path,train_sha,normalization)
    resource=dict(cache=cache,training=training,binding=dict(material='USER',normalization=normalization),
        cache_sha256=sha256(cache_path),query_sha256=query_sha,scope='CONDITION_TRAIN_ONLY')
    service=MaterialDM2(resource,lambda_rel=0)
    reference=MaterialDM2(resource,lambda_rel=0,reference=True)
    numerical=[]
    for expression in ['x0+x1','x0*x1']:
        a,b=service.evaluate_candidate(expression),reference.evaluate_candidate(expression)
        error=abs(reference.ctx.mpf(a)-b)/max(abs(b),reference.ctx.mpf(1))
        if error>reference.ctx.mpf(str(spec['distance_metadata']['relative_distance_tolerance'])):
            raise ValueError('80/110 digit material score agreement failed')
        numerical.append(dict(expression=expression,relative_error=str(error)))
    c={k:spec[k] for k in ['schema_version','profile','kernel','noise','variables','device','lambda_rel',
        'chunk_size','convergence','candidate_coordinates','selection_protocol','search_budget_seconds',
        'stopping_rule','budget_policy','bic_admission','material_gp_tokens','material_stage_operators',
        'operator_contract_id','operator_resource_status','mask_resources']}
    c.update(resource_root=str(repository),material='USER',resource_scope='USER_SUPPLIED_TRAIN',
        condition={'FULL':'Full','SAMPLE70':'70%','SAMPLE40':'40%','NOISE050':'Noise0.5',
                   'NOISE100':'Noise1.0','NOISE200':'Noise2.0'}[condition],seed=seed,
        run_id=f'USER_MATERIAL_V1__{condition}__S{seed:03d}__{train_sha[:16]}',
        status='APPROVED',execution_allowed=True,condition_GP_authorized=True,
        authorization_scope='Explicit user invocation on user-supplied data; not a paper run',
        protocol_id=spec['protocol_id'],resources=json.loads(json.dumps(spec['resources'])),
        Train_SHA256=train_sha,cache_sha256=sha256(cache_path),query_sha256=query_sha,
        normalization=normalization,output_detail='minimal',actual_method='uisr')
    c['resources'].update(train=dict(path=str(train_path),sha256=train_sha),
                          cache=dict(path=str(cache_path),sha256=c['cache_sha256']))
    if validation:
        validation=Path(validation).resolve(strict=True)
        read_train(validation,role='Validation')
        if sha256(validation)==sha256(source):raise ValueError('Validation must not be the Train file')
        c['evaluation_resources']=dict(validation=dict(path=str(validation),sha256=sha256(validation)))
    config=out/'run_config.json'
    with config.open('x',encoding='utf8') as stream:json.dump(c,stream,indent=2,allow_nan=False)
    Resources(config).validate()
    return config,dict(normalization=normalization,Train_SHA256=train_sha,Query_SHA256=query_sha,
        cache_SHA256=c['cache_sha256'],kernel=cache['kernel_type'],fit_metadata=cache['fit_metadata'],
        rows=len(derived),precision_digits=80,reference_precision_digits=110,
        numerical_checks=numerical,source_train_SHA256=sha256(source),provenance=provenance)


def result_summary(db):
    """Present saved production output only; never evaluate or choose a model."""
    def document(name):
        row=db.execute('SELECT payload FROM documents WHERE name=?',(name,)).fetchone()
        return json.loads(row[0]) if row else {}
    selection=document('BIC_SELECTION.json')
    selected=selection.get('selected') or {}
    return dict(status=document('RUN_STATUS.json'),selection_status=selection.get('status'),
        expression=selected.get('selected_branch',{}).get('expression'),
        candidate_id=selected.get('candidate_id'),metrics=document('RUN_METRICS.json'))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository',required=True)
    p.add_argument('--train',required=True)
    p.add_argument('--validation')
    p.add_argument('--condition',choices=CONDITIONS,default='FULL')
    p.add_argument('--seed',type=int,choices=[7,27,47,57,67,87,107,127],default=7)
    p.add_argument('--data-index',type=int,choices=[0,1],default=0)
    p.add_argument('--output',required=True)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--smoke-seconds',type=float)
    p.add_argument('--seeded-child',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args(argv)
    if not args.seeded_child and os.environ.get('PYTHONHASHSEED')!=str(args.seed):
        env=dict(os.environ,PYTHONHASHSEED=str(args.seed),PYTHONDONTWRITEBYTECODE='1')
        forwarded=list(sys.argv[1:] if argv is None else argv)
        return subprocess.call([sys.executable,'-B','-m','uisr.material_user',*forwarded,'--seeded-child'],env=env)
    root=Path(args.repository).resolve(strict=True)
    template=root/'configs/section_4_2/MATERIAL_PUBLIC.json'
    spec=json.loads(template.read_text(encoding='utf8'))
    if (spec['search_budget_seconds']!=900 or spec['lambda_rel']!=0
            or spec['stage_contract']!={'layers':3,'stages':9,'slots':[5,7,7,7,7,7,7,7,7],'top_k':30,'n_down_sample':20}):
        raise ValueError('Unexpected public material scientific contract')
    if args.smoke_seconds is not None and not 0<args.smoke_seconds<900:
        p.error('SMOKE_TEST seconds must be positive and below the formal900s budget')
    out=Path(args.output).resolve()
    if out==root or out.is_relative_to(root/'data') or out.is_relative_to(root/'experiments'):
        p.error('Use a new output outside frozen data/experiments')
    out.mkdir(parents=True,exist_ok=False)
    db=sqlite3.connect(out/'results.sqlite3')
    db.execute('CREATE TABLE documents(name TEXT PRIMARY KEY,sha256 TEXT NOT NULL,payload TEXT NOT NULL)')
    from .cli import clean,run,code_identity
    def save(name,value):
        text=json.dumps(clean(value),sort_keys=True,allow_nan=False)
        with db:db.execute('INSERT INTO documents VALUES(?,?,?)',(name,hashlib.sha256(text.encode()).hexdigest(),text))
    save('USER_DATA_RUN',dict(scope='SMOKE_TEST' if args.smoke_seconds else 'USER_DATA_900S',
        source='USER_SUPPLIED_NOT_PAPER_MATERIAL',protocol_SHA256=sha256(template),
        scientific_protocol=spec,source_SHA256=code_identity(),seed=args.seed,condition=args.condition,
        source_train_SHA256=sha256(args.train),data_index=args.data_index,
        actual_search_budget_seconds=args.smoke_seconds or spec['search_budget_seconds'],
        validation_SHA256=sha256(args.validation) if args.validation else None,Test_used=False))
    monitor=None
    started=time.perf_counter()
    try:
        config,metadata=prepare(args.train,out,root,spec,condition=args.condition,
                               seed=args.seed,data_index=args.data_index,validation=args.validation)
        metadata['preparation_seconds']=time.perf_counter()-started
        save('GP_PREPARATION',metadata)
        if args.prepare_only:
            save('RUN_STATUS.json',dict(status='GP_READY_NO_SEARCH',search_executed=False));return 0
        import torch
        from experiments.section_4_1.runners.runtime_timing import StageMonitor
        from model.token_generator.gp import GP_TokenGenerator
        from model.token_generator.GP.model.pipeline import Pipeline
        from .posterior.material_cache import MaterialDM2
        from .integration import production
        from .integration.dm2_pareto import DM2ParetoRegressor
        from pse_streaming import adapter
        if not torch.cuda.is_available():raise ValueError('Requested material CUDA is unavailable; no CPU fallback')
        torch.set_num_threads(20);torch.set_num_interop_threads(20);torch.cuda.set_device(0)
        monitor=StageMonitor()
        for owner,name,label,device in [(GP_TokenGenerator,'step','GP',False),
            (adapter,'evaluate','PSRN_CUDA',True),(MaterialDM2,'score','MATERIAL_DM2_80_DIGIT_CPU',False),
            (DM2ParetoRegressor,'pareto_update_and_check','PARETO',False),
            (Pipeline,'use_psrn_reward_expressions_to_update','FEEDBACK',False),
            (production,'select_frontier','GAUSSIAN_BIC_TRF',False)]:
            monitor.timed(owner,name,label,device)
        options=(dict(diagnostic_id='DIAGNOSTIC__USER_DATA__'+sha256(config)[:16],
                      diagnostic_seconds=args.smoke_seconds) if args.smoke_seconds else {})
        code=run(config,out,result_sink=save,**options)
        print(json.dumps(dict(output=str(out/'results.sqlite3'),exit_code=code,
                              **result_summary(db)),allow_nan=False))
        return code
    except Exception:
        save('ERROR',dict(traceback=traceback.format_exc()));raise
    finally:
        if monitor:
            monitor.restore();save('STAGE_OBSERVATIONS',dict(samples=monitor.samples))
        save('USER_TASK_TIMING',dict(total_seconds=time.perf_counter()-started,
                                   semantics='Data/GP preparation plus fit and final output; fit-entry search clock is separate'))
        db.close()


def universal_config(c, directory):
    """Strict public parameter contract; reject unsupported backend combinations."""
    import math
    from .selection.production_bic import SELECTION_B_PROTOCOLS
    def keys(x, allowed, required=None):
        if not isinstance(x,dict) or set(x)-set(allowed) or set(required or allowed)-set(x):
            raise ValueError('Unknown or missing configuration fields: '+str(allowed))
    def positive(v, integer=False, zero=False):
        if (type(v) is not int if integer else type(v) not in (int,float)) or not math.isfinite(v) or (v<0 if zero else v<=0):
            raise ValueError('Invalid finite numeric configuration value')
    keys(c,['profile','repository','data','output','seed','search_seconds','device','precision','gp','gp_search','psrn','convergence','lambda_rel','selection_protocol'])
    if c['profile']!='USER':raise ValueError('Expected USER configuration')
    positive(c['seed'],True,True)
    if c['seed']>=2**32:raise ValueError('Seed must be an integer in [0, 2**32)')
    positive(c['search_seconds']);positive(c['lambda_rel'],zero=True)
    if c['device']!='cuda':raise ValueError('This production search supports cuda only; no silent CPU fallback')
    if c['precision']!={'posterior':'float64','dm2':'float64','psrn':'float32'}:
        raise ValueError('USER supports existing float64 posterior/DM2 and native float32 PSRN only; paper material precision stays 80/110')
    if c['selection_protocol'] not in SELECTION_B_PROTOCOLS:raise ValueError('Unknown BIC parameterization protocol')
    d=c['data'];keys(d,['train','validation','test','inputs','target','uncertainty','normalization'])
    if not isinstance(d['inputs'],list) or len(d['inputs'])!=2:raise ValueError('Production BIC currently supports exactly two inputs')
    columns=d['inputs']+[d['target'],d['uncertainty']]
    if any(not isinstance(x,str) or not x for x in columns) or len(set(columns))!=4:raise ValueError('Distinct column names required')
    if d['normalization'] not in ('none','train_median'):raise ValueError('Unsupported external normalization')
    for v in [c['repository'],c['output'],d['train']]:
        if not isinstance(v,str) or not v:raise ValueError('Nonempty paths required')
    for role in ['validation','test']:
        if d[role] is not None and (not isinstance(d[role],str) or not d[role]):raise ValueError('Optional data paths must be strings or null')
    g=c['gp'];keys(g,['kernel','variance','length_scales','normalization','jitter','query'])
    if g['kernel'] not in ('RBF','MATERN32'):raise ValueError('Unsupported GP kernel')
    positive(g['variance']);positive(g['jitter'],zero=True)
    if not isinstance(g['length_scales'],list) or len(g['length_scales']) not in (1,2):raise ValueError('One or two ARD length scales required')
    for v in g['length_scales']:positive(v)
    if g['normalization'] not in ('none','train_standard'):raise ValueError('Unsupported GP normalization')
    if not isinstance(g['query'],str) or not g['query']:raise ValueError('Query is train or a CSV path')
    q=c['gp_search'];keys(q,['epoch','pops','tournsize','max_height','max_const','cxpb','mutpb','times','hof_size','token_discount','reward_end_threshold','has_const','const_optimize'])
    for k in ['epoch','pops','tournsize','max_height','times','hof_size']:positive(q[k],True)
    positive(q['max_const'],True,True)
    for k in ['cxpb','mutpb','token_discount']:
        positive(q[k],zero=True)
        if q[k]>1:raise ValueError('Probability/discount outside [0,1]')
    positive(q['reward_end_threshold'],zero=True)
    if any(type(q[k]) is not bool for k in ['has_const','const_optimize']):raise ValueError('Boolean GP settings required')
    p=c['psrn'];keys(p,['operators','layers','stages','top_k','chunk_size','n_down_sample'])
    vocabularies=[['Add','Mul','SemiSub','SemiDiv','Identity','Sin','Cos','Exp','Log'],['Add','Sub','Mul','Div','Pow2','Sqrt','Log','Exp']]
    if p['operators'] not in vocabularies or type(p['layers']) is not int or p['layers']!=3:
        raise ValueError('Only verified native9/physics8 ordered vocabularies and 3-layer DR resources are supported')
    if not isinstance(p['stages'],list) or not p['stages']:raise ValueError('Nonempty stage schedule required')
    for stage in p['stages']:
        keys(stage,['slots','seconds']);positive(stage['seconds'])
        if type(stage['slots']) is not int or stage['slots'] not in (5,7):raise ValueError('Verified masks support 5/7 slots only')
    for k in ['top_k','chunk_size','n_down_sample']:positive(p[k],True)
    keys(c['convergence'],['minimum','patience'])
    for v in c['convergence'].values():positive(v,True)
    root=(directory/c['repository']).resolve(strict=True)
    if not (root/'configs/section_4_2/MATERIAL_PUBLIC.json').is_file():raise ValueError('Repository scientific resources missing')
    return root, columns


def universal_main(argv=None):
    """One configurable entry; scientific operations remain in production classes."""
    parser=argparse.ArgumentParser(description='Configurable UISR production algorithm')
    parser.add_argument('--config',required=True)
    for name in ['repository','dataset','noise','replicate','mode','condition','output']:
        parser.add_argument('--'+name)
    for name in ['seed','data-index']:parser.add_argument('--'+name,type=int)
    parser.add_argument('--smoke-seconds',type=float)
    args=parser.parse_args(argv)
    path=Path(args.config).resolve(strict=True);c=json.loads(path.read_text(encoding='utf-8'))
    overrides={k:v for k,v in vars(args).items() if k!='config' and v is not None}
    if c.get('organization')=='PUBLIC_PARAMETERIZED_4_1_V1':
        root=(path.parent/c['common']['resource_root']).resolve()
        c=dict(profile='SYNTHETIC',repository=str(root),dataset='F1_LINEAR',noise='S002',replicate='R01',seed=c['search_seeds'][0],mode='P1',output=str(root/'runs/paper-synthetic'))
        c.update(overrides)
    elif path.name=='MATERIAL_PUBLIC.json' and c.get('profile')=='4.2':
        root=path.parents[2]
        index=overrides.get('data_index',0)
        if index not in (0,1):raise ValueError('Paper material data index is 0/1')
        material='Cr2O3' if index==0 else 'PU'
        c=dict(profile='MATERIAL',repository=str(root),train=str(root/'data/experimental'/material/'train.csv'),validation=str(root/'data/experimental'/material/'validation.csv'),condition='FULL',seed=c['search_seeds'][0],data_index=index,output=str(root/'runs/paper-material'))
        c.update(overrides)
    elif overrides:
        if c.get('profile') in ('SYNTHETIC','MATERIAL'):c.update(overrides)
        else:raise ValueError('USER parameters are set in the configuration, not paper CLI overrides')
    # Paper wrappers call the existing exact scientific paths, not a new engine.
    if c.get('profile') in ('SYNTHETIC','MATERIAL'):
        profile=c['profile'];allowed=({'profile','repository','dataset','noise','replicate','seed','mode','output','smoke_seconds'} if profile=='SYNTHETIC' else {'profile','repository','train','validation','condition','seed','data_index','output','smoke_seconds'})
        if set(c)-allowed:raise ValueError('Unknown paper configuration field')
        for k in ['repository','output']:
            if k not in c:raise ValueError('Missing paper run path')
        paper_root=(path.parent/c['repository']).resolve()
        forward=[]
        for k,v in c.items():
            if k=='profile' or v is None:continue
            if k=='repository':v=str(paper_root)
            elif k in ('train','validation','output'):v=str((paper_root/v).resolve())
            forward.extend(['--'+k.replace('_','-'),str(v)])
        if profile=='SYNTHETIC':
            from .reproduce import main as paper
        else:paper=main
        return paper(forward)
    root,columns=universal_config(c,path.parent)
    if os.environ.get('PYTHONHASHSEED')!=str(c['seed']):
        env=dict(os.environ,PYTHONHASHSEED=str(c['seed']),PYTHONDONTWRITEBYTECODE='1')
        return subprocess.call([sys.executable,'-B','-m','uisr.cli','run','--config',str(path)],env=env)
    def source(value):return (root/value).resolve(strict=True)
    train=source(c['data']['train']);frame=read_train(train,columns=columns,normalization=c['data']['normalization'])
    validation=source(c['data']['validation']) if c['data']['validation'] else None
    val=read_train(validation,role='Validation',columns=columns) if validation else None
    if validation and sha256(validation)==sha256(train):raise ValueError('Validation must differ from Train')
    out=(root/c['output']).resolve()
    if out==root or any(out.is_relative_to(root/d) for d in ['data','configs','experiments','uisr','model','pse_streaming','utils','dr_mask']):raise ValueError('Use a new output outside protected resources/source')
    result_path=out/'results.sqlite3'
    inputs=[path,train,validation]
    inputs.extend((root/c['data'][role]).resolve() for role in ['test'] if c['data'][role])
    if c['gp']['query']!='train':inputs.append((root/c['gp']['query']).resolve())
    if any(p is not None and p.resolve()==result_path.resolve() for p in inputs):
        raise ValueError('Output database must not replace an input or configuration file')
    if result_path.is_symlink():raise ValueError('Output database must not be a symbolic link')
    out.mkdir(parents=True,exist_ok=True)
    existing=result_path.exists()
    db=sqlite3.connect(result_path,timeout=0)
    try:
        # Replace only UISR-owned documents atomically; leave other files untouched.
        db.execute('BEGIN EXCLUSIVE')
        if existing:
            fields=[row[1] for row in db.execute('PRAGMA table_info(documents)')]
            if fields!=['name','sha256','payload']:raise ValueError('Existing database is not a UISR result database')
            owner=db.execute("SELECT payload FROM documents WHERE name='USER_DATA_RUN'").fetchone()
            if not owner or json.loads(owner[0]).get('source')!='USER_SUPPLIED_NOT_PAPER_MATERIAL':
                raise ValueError('Refusing to overwrite an unrelated result database')
            db.execute('DELETE FROM documents')
        else:
            db.execute('CREATE TABLE documents(name TEXT PRIMARY KEY,sha256 TEXT NOT NULL,payload TEXT NOT NULL)')
        db.commit()
    except BaseException:
        db.rollback();db.close();raise
    from .cli import clean,code_identity,export_selection
    def save(name,value):
        text=json.dumps(clean(value),sort_keys=True,allow_nan=False)
        with db:db.execute('INSERT INTO documents VALUES(?,?,?)',(name,hashlib.sha256(text.encode()).hexdigest(),text))
    monitor=None;model=None;started=time.perf_counter()
    try:
        from .posterior.gp_posterior import GPPosterior,TrainData
        from .posterior.kernel_factory import kernel_factory
        from .posterior.noise_model import NoiseModel
        from .integration.posterior41 import BoundPosterior41
        from .integration.production import ProductionUISRRegressor
        from .selection.production_bic import SelectionTrain
        import torch,yaml
        if not torch.cuda.is_available():raise ValueError('Requested CUDA unavailable')
        torch.set_num_threads(20);torch.set_num_interop_threads(20);torch.cuda.set_device(0)
        raw=frame[COLUMNS[:2]].to_numpy(dtype=np.float64);y=frame.mu_target.to_numpy(dtype=np.float64);u=frame.u_mu.to_numpy(dtype=np.float64)
        reference=np.median(raw,axis=0) if c['data']['normalization']=='train_median' else np.ones(2)
        X=raw/reference;noise=NoiseModel('known_heteroscedastic',u_mu=u);data=TrainData(X,y)
        g=c['gp'];gp=GPPosterior(kernel_factory(g['kernel'],g['variance'],g['length_scales']),noise,g['normalization'],jitter=g['jitter']);gp.fit(data)
        if g['query']=='train':query=X
        else:
            query_path=source(g['query'])
            if c['data']['test'] and query_path==(root/c['data']['test']).resolve():
                raise ValueError('Test cannot be the GP/DM2 Query source')
            q=pd.read_csv(query_path)
            if list(q)!=c['data']['inputs'] or len(q)<2:raise ValueError('Query CSV must contain the two input columns in order')
            query=q.to_numpy(dtype=np.float64)/reference
        posterior=BoundPosterior41.from_computed(gp,data,query,sha256(train))
        physics=c['psrn']['operators']==['Add','Sub','Mul','Div','Pow2','Sqrt','Log','Exp']
        # Reuse exact resource identities; never substitute a different mask.
        spec=json.loads((root/('configs/section_4_2/MATERIAL_PUBLIC.json' if physics else 'configs/section_4_1/SYNTHETIC_PUBLIC.json')).read_text())
        resource_spec=spec['resources'] if physics else next(iter(spec['groups'].values()))['resources']
        def resource(name):
            item=resource_spec[name];p=root/item['path']
            if sha256(p)!=item['sha256']:raise ValueError('Resource SHA mismatch: '+name)
            return p
        token=yaml.safe_load(resource('token_config').read_text(encoding='utf-8'))
        if physics:
            from .resources import material_token_configuration,MATERIAL_GP_TOKENS
            token=material_token_configuration(token,list(MATERIAL_GP_TOKENS))
        for k,v in c['gp_search'].items():
            section='base' if k in ('epoch','has_const','const_optimize','reward_end_threshold') else 'gp'
            token['GP'][section][k]=v
        stages={'default':{'operators':c['psrn']['operators'],'time_limit':900,'n_psrn_inputs':7,'n_sample_variables':2},'stages':[{'time_limit':s['seconds'],'n_psrn_inputs':s['slots']} for s in c['psrn']['stages']]}
        masks=[resource('mask_'+str(slots)) for slots in set(s['slots'] for s in c['psrn']['stages'])]
        if len(set(p.parent for p in masks))!=1:raise ValueError('Stage masks must share one resource directory')
        cfg_sha=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest();run_id='USER__S'+str(c['seed'])+'__'+cfg_sha[:16]
        save('USER_DATA_RUN',dict(source='USER_SUPPLIED_NOT_PAPER_MATERIAL',scope='USER_CONFIG',protocol_SHA256=cfg_sha,scientific_protocol={'search_seeds':[c['seed']]},source_SHA256=code_identity(),seed=c['seed'],condition='USER',data_index=0,actual_search_budget_seconds=c['search_seconds'],source_train_SHA256=sha256(train),validation_SHA256=sha256(validation) if validation else None,field_mapping=columns,Test_used=False))
        save('GP_PREPARATION',dict(kernel=g['kernel'],normalization={'median_reference':reference.tolist(),'center':gp.center.tolist(),'scale':gp.scale.tolist()},Train_SHA256=sha256(train),Query_SHA256=posterior.query_id,binding=posterior.binding,precision='float64',fit_seconds=time.perf_counter()-started))
        save('RUN_MANIFEST.json',dict(config=dict(c,run_id=run_id),actual_token_config=token,actual_stages=stages,mask_SHA256={str(p):sha256(p) for p in masks}))
        from experiments.section_4_1.runners.runtime_timing import StageMonitor
        from model.token_generator.gp import GP_TokenGenerator
        from model.token_generator.GP.model.pipeline import Pipeline
        from .uncertainty.dm2 import DM2
        from .integration.dm2_pareto import DM2ParetoRegressor
        from .integration import production
        from pse_streaming import adapter
        monitor=StageMonitor()
        for owner,name,label,cuda in [(GP_TokenGenerator,'step','GP',False),(adapter,'evaluate','PSRN_CUDA',True),(DM2,'score','DM2',False),(DM2ParetoRegressor,'pareto_update_and_check','PARETO',False),(Pipeline,'use_psrn_reward_expressions_to_update','FEEDBACK',False),(production,'select_frontier','GAUSSIAN_BIC_TRF',False)]:monitor.timed(owner,name,label,cuda)
        model=ProductionUISRRegressor(variables=['x0','x1'],token_generator='GP',device=c['device'],stage_config=stages,token_generator_config=token,dr_mask_dir=str(masks[0].parent),n_symbol_layers=c['psrn']['layers'],posterior=posterior,lambda_rel=c['lambda_rel'],selection_training=SelectionTrain(data,noise,sha256(train),posterior.resource_id),run_id=run_id,chunk_size=c['psrn']['chunk_size'],selection_protocol=c['selection_protocol'],min_search_generations=c['convergence']['minimum'],stagnation_patience=c['convergence']['patience'])
        tx=torch.tensor(X,dtype=torch.float32,device=c['device']);ty=torch.tensor(y,dtype=torch.float32,device=c['device']).reshape(-1,1)
        save('GPU_RUNTIME.json',dict(GPU=torch.cuda.get_device_name(0),actual_X_device=str(tx.device),actual_y_device=str(ty.device),torch=torch.__version__))
        model.fit_fixed_budget(tx,ty,seconds=c['search_seconds'],n_down_sample=c['psrn']['n_down_sample'],top_k=c['psrn']['top_k'],probe=None,use_threshold=False,real_time_display=False)
        selection=model.final_selection;save('FROZEN_FRONTIER.json',json.loads(model.frozen_frontier_json));save('BIC_SELECTION.json',selection)
        status=dict(status=model.search_stop_reason,fit_returned=True,fixed_budget_result=model.fixed_budget_result,
            stop_detail=('GLOBAL_BUDGET_REACHED' if model.fixed_budget_result['search_seconds']>=c['search_seconds'] else 'STAGE_SCHEDULE_EXHAUSTED_OR_NATIVE_STOP'))
        export_token=__import__('uisr.cli',fromlist=['_RESULT_SINK'])._RESULT_SINK.set(save)
        try:export_selection(out,selection)
        finally:__import__('uisr.cli',fromlist=['_RESULT_SINK'])._RESULT_SINK.reset(export_token)
        metrics=dict(Train_RMSE=None,Validation_RMSE=None,Test_RMSE=None,Test_status='NOT_EVALUATED_NO_MODEL' if c['data']['test'] else 'NOT_REQUESTED')
        if selection.get('status')=='PASS':
            expression=selection['selected']['selected_branch']['expression']
            save('LOCKED_MODEL',dict(expression=expression,candidate_id=selection['selected']['candidate_id'],field_mapping=columns,Train_reference=reference.tolist(),config_SHA256=cfg_sha,Test_used_for_selection=False))
            metrics['Train_RMSE']=float(np.sqrt(np.mean((model.predict(X)-y)**2)))
            if val is not None:
                vp=model.predict(val[COLUMNS[:2]].to_numpy()/reference)
                if np.isfinite(vp).all():metrics['Validation_RMSE']=float(np.sqrt(np.mean((vp-val.mu_target.to_numpy())**2)))
                else:metrics['Validation_status']='OUT_OF_DOMAIN_OR_NONFINITE'
            # Only now resolve/read Test. The model/parameters are already locked.
            if c['data']['test']:
                test=source(c['data']['test'])
                if sha256(test) in {sha256(train),sha256(validation) if validation else None}:raise ValueError('Test must differ from Train/Validation')
                tf=read_train(test,role='Test',columns=columns);observed=tf.mu_target.to_numpy();predicted=model.predict(tf[COLUMNS[:2]].to_numpy()/reference)
                if not np.isfinite(predicted).all():raise ValueError('Invalid locked-model Test predictions')
                metrics.update(Test_RMSE=float(np.sqrt(np.mean((observed-predicted)**2))),Test_status='EVALUATED_AFTER_BIC_LOCK')
                save('TEST_EVALUATION',dict(observed=observed.tolist(),predicted=predicted.tolist(),Test_SHA256=sha256(test),refit=False,Test_used_for_selection=False))
        save('RUN_METRICS.json',metrics);save('RUN_STATUS.json',status)
        print(json.dumps(dict(output=str(out/'results.sqlite3'),status=status,selection_status=selection.get('status'),expression=selection.get('selected',{}).get('selected_branch',{}).get('expression') if selection.get('selected') else None,metrics=metrics),allow_nan=False))
        return 0
    except KeyboardInterrupt:
        save('RUN_STATUS.json',dict(status='USER_INTERRUPTED',fit_returned=False));raise
    except Exception:
        save('ERROR',dict(traceback=traceback.format_exc()));save('RUN_STATUS.json',dict(status='FAILED',fit_returned=False));raise
    finally:
        if monitor:monitor.restore();save('STAGE_OBSERVATIONS',dict(samples=monitor.samples))
        save('USER_TASK_TIMING',dict(total_seconds=time.perf_counter()-started));db.close()


if __name__=='__main__':raise SystemExit(main())
