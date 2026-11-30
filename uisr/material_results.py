"""Read-only UISR user-run aggregation, pre-Test model locking, and Test evaluation.

No search, posterior construction, fitting, symbolic rewriting or structure
classification is performed. Structures must be confirmed by the researcher.
"""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

from .resources import sha256
from .selection.safe_ast_evaluator import evaluate_ast


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def read_run(path):
    """Validate the saved payload identities without changing the run database."""
    path=Path(path).resolve(strict=True)
    c=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    try:
        rows=list(c.execute('SELECT name,sha256,payload FROM documents ORDER BY name'))
    finally:c.close()
    if any(hashlib.sha256(text.encode()).hexdigest()!=h for _,h,text in rows):
        raise ValueError('Result payload SHA mismatch: '+str(path))
    d={name:json.loads(text) for name,_,text in rows}
    user=d.get('USER_DATA_RUN',{})
    if user.get('source')!='USER_SUPPLIED_NOT_PAPER_MATERIAL':
        raise ValueError('Only public UISR user-data results are accepted')
    config=d.get('RUN_MANIFEST.json',{}).get('config',{})
    gp=d.get('GP_PREPARATION',{})
    status=d.get('RUN_STATUS.json',{})
    budget=user.get('actual_search_budget_seconds',
                    status.get('fixed_budget_result',{}).get('budget_seconds'))
    if budget is None and user.get('scope')=='USER_DATA_900S':budget=900
    if budget is None:raise ValueError('Actual budget is unverified; cannot combine this run')
    validation=user.get('validation_SHA256',config.get('evaluation_resources',{}).get('validation',{}).get('sha256'))
    data_index=user.get('data_index',gp.get('provenance',{}).get('data_index'))
    if data_index is None:raise ValueError('Dataset RNG identity is missing')
    sources={k:v for k,v in user.get('source_SHA256',{}).items() if
             k.startswith(('model/','pse_streaming/','utils/','uisr/selection/',
                           'uisr/uncertainty/','uisr/integration/','uisr/posterior/'))}
    if not sources:raise ValueError('Scientific source identity is missing')
    key=dict(protocol=user['protocol_SHA256'],source_train=user['source_train_SHA256'],
             condition=user['condition'],data_index=data_index,budget=budget,validation=validation,
             scientific_sources=sources)
    selection=d.get('BIC_SELECTION.json',{})
    selected=selection.get('selected') if selection.get('status')=='PASS' else None
    model=selected.get('selected_branch') if selected else None
    normalization=gp.get('normalization')
    usable=bool(model and isinstance(model.get('expression'),str) and normalization
                and status.get('fit_returned') and 'ERROR' not in d)
    terminal=bool(status.get('fit_returned') or 'ERROR' in d or status.get('status') in ('FAIL','FAILED','ERROR','NOT_READY'))
    run_id=config.get('scientific_template_id',config.get('run_id'))
    if not run_id:
        # Failed before fit: keep the explicit source/condition/seed identity.
        run_id=f"USER_FAILED__{user['condition']}__S{user['seed']:03d}__{user['source_train_SHA256'][:16]}"
    metrics=d.get('RUN_METRICS.json',{})
    if usable and any(v is not None and (not finite(v) or v<0)
                      for v in (metrics.get('Train_RMSE'),metrics.get('Validation_RMSE'))):
        raise ValueError('Invalid saved nonnegative RMSE')
    return dict(path=str(path),documents_SHA256=digest([(n,h) for n,h,_ in rows]),
        run_id=run_id,seed=user['seed'],cohort_key=key,terminal=terminal,
        status=status.get('status','FAILED' if 'ERROR' in d else 'INCOMPLETE'),
        model_available=usable,execution_success=bool(status.get('fit_returned') and 'ERROR' not in d),
        expression=model['expression'] if usable else None,
        candidate_id=selected.get('candidate_id') if usable else None,
        parameters=model.get('fitted_parameters') if usable else None,
        field_mapping=user.get('field_mapping'),
        complexity=selected.get('Complexity') if usable else None,
        parameter_count=selected.get('parameter_count') if usable else None,
        normalization=normalization if usable else None,
        Train_RMSE=metrics.get('Train_RMSE') if usable else None,
        Validation_RMSE=metrics.get('Validation_RMSE') if usable else None,
        source_train_SHA256=user['source_train_SHA256'],Train_SHA256=gp.get('Train_SHA256'),
        validation_SHA256=validation,original_search_seeds=user['scientific_protocol']['search_seeds'],
        extension_search_seeds=user['scientific_protocol'].get('extension_search_seeds',[]),
        scientific_bindings=dict(Train_SHA256=gp.get('Train_SHA256'),Query_SHA256=gp.get('Query_SHA256'),
            cache_SHA256=gp.get('cache_SHA256'),normalization=normalization,
            runtime_config={k:config[k] for k in ['kernel','noise','variables','device','lambda_rel',
                'chunk_size','convergence','selection_protocol','stopping_rule','budget_policy',
                'bic_admission','material_gp_tokens','material_stage_operators'] if k in config},
            versions=d.get('RUN_MANIFEST.json',{}).get('installed_versions')))


def finite(value):
    return type(value) in (int,float) and np.isfinite(value)


def numeric_summary(values):
    values=[float(v) for v in values if finite(v)]
    if not values:return dict(n=0,mean=None,median=None,q1=None,q3=None,iqr=None)
    q1,median,q3=np.quantile(values,[.25,.5,.75],method='linear')
    return dict(n=len(values),mean=float(np.mean(values)),median=float(median),
                q1=float(q1),q3=float(q3),iqr=float(q3-q1))


def read_reviews(path):
    if path is None:return {},None
    result={}
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if not {'run_id','structure_group','review_status'}<=set(row):
                raise ValueError('Review CSV requires run_id,structure_group,review_status')
            if row['run_id'] in result:raise ValueError('Duplicate reviewed run_id')
            result[row['run_id']]=dict(group=row['structure_group'],status=row['review_status'])
    return result,sha256(path)


def aggregate(paths, planned_seeds=None, reviews=None):
    runs=[read_run(p) for p in paths]
    if not runs:raise ValueError('At least one existing result database required')
    planned=list(runs[0]['original_search_seeds'] if planned_seeds is None else planned_seeds)
    if not planned or len(set(planned))!=len(planned):raise ValueError('Unique planned seeds required')
    base=runs[0]['original_search_seeds'];extension=runs[0]['extension_search_seeds']
    if set(planned) not in [set(base),set(extension),set(base+extension)]:
        raise ValueError('Use the frozen base5, explicit extension3, or explicitly combined8 cohort')
    if len({r['seed'] for r in runs})!=len(runs) or len({r['run_id'] for r in runs})!=len(runs):
        raise ValueError('Duplicate scientific run/seed; retries cannot inflate sample size')
    if any(r['seed'] not in planned for r in runs):raise ValueError('Run seed outside the declared cohort')
    if any(r['cohort_key']!=runs[0]['cohort_key'] for r in runs):
        raise ValueError('Do not mix conditions, data, normalization source, budgets or Validation splits')
    # A failed attempt may lack GP outputs; compare each available actual binding,
    # without inventing missing identities or assuming a protocol name suffices.
    for field in runs[0]['scientific_bindings']:
        values=[r['scientific_bindings'][field] for r in runs
                if r['scientific_bindings'][field] not in (None,{})]
        if any(v!=values[0] for v in values):
            raise ValueError('Different actual scientific binding: '+field)
    reviews=reviews or {}
    if set(reviews)-{r['run_id'] for r in runs}:raise ValueError('Review contains foreign run IDs')
    valid=[r for r in runs if r['model_available']]
    confirmed=[r for r in valid if reviews.get(r['run_id'],{}).get('status')=='CONFIRMED'
               and reviews[r['run_id']].get('group')]
    counts=Counter(reviews[r['run_id']]['group'] for r in confirmed)
    complete=len(runs)==len(planned) and all(r['terminal'] for r in runs)
    reviewed=len(confirmed)==len(valid)
    modes=sorted(g for g,n in counts.items() if n==max(counts.values())) if counts else []
    return dict(planned_seeds=planned,planned_n=len(planned),recorded_n=len(runs),
        missing_n=len(planned)-len(runs),incomplete_n=sum(not r['terminal'] for r in runs),
        execution_success_n=sum(r['execution_success'] for r in runs),
        engineering_failed_n=sum(r['terminal'] and not r['execution_success'] for r in runs),
        valid_n=len(valid),no_model_n=sum(r['terminal'] and r['execution_success'] and not r['model_available'] for r in runs),
        model_availability_all_planned=len(valid)/len(planned),
        Train_RMSE=numeric_summary([r['Train_RMSE'] for r in valid]),
        Validation_RMSE=numeric_summary([r['Validation_RMSE'] for r in valid]),
        native_complexity=numeric_summary([r['complexity'] for r in valid]),
        complexity_definition='Saved native candidate Complexity; no new complexity metric',
        quantile_definition='numpy.quantile(method=linear); IQR=q75-q25; explicit valid-value n',
        structure_status='CONFIRMED' if complete and reviewed and counts else 'UNVERIFIED',
        confirmed_n=len(confirmed),structure_counts=dict(counts),tied_modal_groups=modes,
        repeatability_all_planned=max(counts.values())/len(planned) if complete and reviewed and counts else None,
        repeatability_valid_models=max(counts.values())/len(valid) if complete and reviewed and counts else None,
        complete=complete,all_valid_models_reviewed=reviewed,runs=runs)


def lock_representative(summary, reviews, output, reviews_sha=None):
    if not summary['complete'] or not summary['all_valid_models_reviewed']:
        raise ValueError('Representative BLOCKED: all planned runs must be terminal and all models reviewed')
    modes=summary['tied_modal_groups']
    eligible=[r for r in summary['runs'] if r['model_available'] and reviews[r['run_id']]['group'] in modes]
    if not eligible:raise ValueError('No confirmed modal structure/model available')
    if any(not finite(r['Validation_RMSE']) for r in eligible):
        raise ValueError('Representative BLOCKED: missing/invalid Validation metric in a modal group')
    chosen=min(eligible,key=lambda r:(r['Validation_RMSE'],r['run_id']))
    lock=dict(schema_version=1,status='LOCKED_VALIDATION_SELECTED',
        selector_source_SHA256=sha256(__file__),
        rule='Highest researcher-confirmed structure frequency, then Validation RMSE, then lexicographic run_id',
        planned_seeds=summary['planned_seeds'],planned_n=summary['planned_n'],
        structure_counts=summary['structure_counts'],tied_modal_groups=modes,
        reviews=reviews,reviews_SHA256=reviews_sha,selected=chosen,
        source_runs=[dict(path=r['path'],documents_SHA256=r['documents_SHA256']) for r in summary['runs']],
        Test_used_for_selection=False)
    lock['lock_SHA256']=digest(lock)
    with Path(output).open('x',encoding='utf8') as f:json.dump(lock,f,indent=2,allow_nan=False)
    return lock


def evaluate_test(lock_path, test_path):
    """Validate the existing lock first, then read Test; no model selection call."""
    lock=json.loads(Path(lock_path).read_text(encoding='utf8'))
    payload={k:v for k,v in lock.items() if k!='lock_SHA256'}
    if (lock.get('schema_version')!=1 or lock.get('status')!='LOCKED_VALIDATION_SELECTED'
            or lock.get('Test_used_for_selection') is not False
            or digest(payload)!=lock.get('lock_SHA256')):
        raise ValueError('A valid pre-Test representative lock is required')
    selected=lock['selected'];current=None
    for reference in lock['source_runs']:
        run=read_run(reference['path'])
        if run['documents_SHA256']!=reference['documents_SHA256']:
            raise ValueError('Locked source run changed')
        if run['run_id']==selected['run_id']:current=run
    if current is None or current!=selected:raise ValueError('Locked model identity differs from saved BIC result')
    # Test is not opened, hashed or passed to any selector before the lock check.
    from .material_user import read_train
    test_path=Path(test_path).resolve(strict=True)
    test_sha=sha256(test_path)
    if test_sha in {selected['source_train_SHA256'],selected['Train_SHA256'],selected['validation_SHA256']}:
        raise ValueError('Test must differ from Train and Validation')
    frame=read_train(test_path,role='Test',columns=selected.get('field_mapping'))
    reference=np.asarray(selected['normalization']['median_reference'],dtype=np.float64)
    if reference.shape!=(2,) or not np.isfinite(reference).all() or np.any(reference==0):
        raise ValueError('Invalid locked Train normalization')
    X=frame[['T_mN','v_mm_s']].to_numpy(dtype=np.float64)/reference
    y=frame.mu_target.to_numpy(dtype=np.float64)
    prediction=np.broadcast_to(evaluate_ast(ast.parse(selected['expression'],mode='eval'),
                              {'x0':X[:,0],'x1':X[:,1]}),y.shape)
    if not np.isfinite(prediction).all():raise ValueError('Locked expression invalid/nonfinite on Test domain')
    return dict(status='PASS',evaluation_scope='INDEPENDENT_TEST_OF_PRELOCKED_VALIDATION_SELECTED_MODEL',
        evaluator_source_SHA256=sha256(__file__),
        run_id=selected['run_id'],candidate_id=selected['candidate_id'],expression=selected['expression'],
        lock_SHA256=lock['lock_SHA256'],Test_SHA256=test_sha,Test_n=len(y),
        Test_RMSE=float(np.sqrt(np.mean((y-prediction)**2))),
        Train_normalization=selected['normalization'],refit=False,Test_used_for_selection=False,
        observed=y.tolist(),predicted=prediction.tolist())


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    summary_parser=commands.add_parser('material-results')
    summary_parser.add_argument('--results',nargs='+',required=True)
    summary_parser.add_argument('--planned-seeds',type=int,nargs='+')
    summary_parser.add_argument('--reviews')
    summary_parser.add_argument('--lock',help='New pre-Test lock file; never overwrite an old lock')
    test_parser=commands.add_parser('material-test')
    test_parser.add_argument('--lock',required=True)
    test_parser.add_argument('--test',required=True)
    test_parser.add_argument('--output',required=True,help='New Test evaluation JSON; source runs remain read-only')
    args=parser.parse_args(argv)
    if args.command=='material-results':
        reviews,review_sha=read_reviews(args.reviews)
        result=aggregate(args.results,args.planned_seeds,reviews)
        if args.lock:
            locked=lock_representative(result,reviews,args.lock,review_sha)
            result['representative_run_id']=locked['selected']['run_id']
            result['lock_SHA256']=locked['lock_SHA256']
    else:
        result=evaluate_test(args.lock,args.test)
        result['evaluation_SHA256']=digest(result)
        with Path(args.output).open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
