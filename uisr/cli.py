"""Configuration-driven wrapper of the verified UISR production class."""
import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import traceback
from contextvars import ContextVar

from .resources import Resources, FrozenPosterior41, NotReadyError, sha256

_RESULT_SINK = ContextVar('uisr_result_sink', default=None)


def clean(value):
    import numpy as np
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not __import__('math').isfinite(value):
        return str(value)
    return value


def save(out, name, value):
    if _RESULT_SINK.get() is not None:
        _RESULT_SINK.get()(name, clean(value)); return
    (out / name).write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding='utf-8')


def table(out, name, rows, fields):
    if _RESULT_SINK.get() is not None:
        _RESULT_SINK.get()(name, dict(fields=fields, rows=clean(rows))); return
    with (out / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(clean(rows))


def code_identity():
    base = Path(__file__).resolve().parent.parent
    return {p.relative_to(base).as_posix(): sha256(p)
            for package in ['uisr','pse_streaming','model','utils']
            for p in sorted((base/package).rglob('*.py'))}


def export_selection(out, selection):
    """Export the already scored parameters; never invoke fitting or selection."""
    eligible = {x['candidate_id']: x for x in selection.get('candidates', []) if x['status']=='PASS'}
    ranking = []
    for rank, cid in enumerate(selection.get('ranking', []), 1):
        item = eligible[cid]; b = item['selected_branch']
        ranking.append(dict(rank=rank, candidate_id=cid, expression=b['expression'],
                     parameters=json.dumps(b['fitted_parameters'],sort_keys=True),
                     k=item['parameter_count'], log_likelihood=b['log_likelihood'], BIC=b['BIC']))
    fields = ['rank','candidate_id','expression','parameters','k','log_likelihood','BIC']
    table(out, 'BIC_RANKING.csv', ranking, fields)
    table(out, 'FINAL_EXPRESSIONS.csv', ranking[:1], fields)


def save_text(out, name, value):
    if _RESULT_SINK.get() is not None:
        _RESULT_SINK.get()(name, {'format': 'utf8', 'text': value})
    else:
        (out/name).write_text(value, encoding='utf-8')


def run_material_pse(resources, out):
    """Bind material inputs to the existing native PSE adapter, not UISR P0."""
    import ast
    import numpy as np
    import torch
    from experiments.section_4_1.runners import comparison_native_pse as native_adapter
    native_run=native_adapter.run
    from .selection.safe_ast_evaluator import evaluate_ast
    r=resources;c=r.config
    if c.get('status')!='APPROVED' or c.get('execution_allowed') is not True:
        raise NotReadyError('PSE material scientific protocol not approved')
    if c.get('actual_method')!='pse': raise ValueError('Explicit native PSE profile required')
    contract=c.get('native_pse_execution',{})
    if contract.get('cpu_threads')!=20 or contract.get('selection')!='NATIVE_MINIMUM_MSE':
        raise NotReadyError('Native PSE device/thread/selection contract not frozen')
    adapter_sha=sha256(native_adapter.__file__)
    if contract.get('adapter_sha256')!=adapter_sha:
        raise NotReadyError('Native PSE adapter source identity mismatch')
    if (not torch.cuda.is_available() or torch.get_num_threads()!=20 or
            torch.get_num_interop_threads()!=20):
        raise NotReadyError('Native PSE requires CUDA and the frozen 20/20 thread contract')
    data=r.material_posterior.resource['training']
    X=data['raw']/r.material_posterior.resource['binding']['normalization']['median_reference']
    y=np.asarray(data['y']).reshape(-1)
    config=dict(seed=c['seed'],budget_seconds=c['search_budget_seconds'],parameters=dict(
        operators=c['material_stage_operators'],token_generator='GP',device=c['device'],
        chunk_size=c['chunk_size'],use_const=contract['use_const']))
    events=[]
    result=native_run(config,X,y,r.stages,r.token_config,r.mask_dir,
                      lambda name,**kw:events.append(dict(event=name,**kw)))
    result['adapter_source_sha256']=adapter_sha
    # Interpret the exact native selected expression; never refit or use Test.
    tree=ast.parse(result['expression'],mode='eval')
    def predict(x):
        value=evaluate_ast(tree,{'x0':x[:,0],'x1':x[:,1]})
        value=np.broadcast_to(value,(len(x),))
        if not np.isfinite(value).all():raise ValueError('Nonfinite locked PSE prediction')
        return value
    metrics=dict(Train_RMSE=float(np.sqrt(np.mean((predict(X)-y)**2))),
                 Validation_RMSE=None,Test_RMSE=None,Test_status='NOT_AUTHORIZED',model_locked=True)
    entry=c.get('evaluation_resources',{}).get('validation')
    if entry:
        import pandas as pd
        path=Path(entry['path']);path=path if path.is_absolute() else r.root/path
        if sha256(path)!=entry['sha256']:raise ValueError('Validation SHA mismatch')
        frame=pd.read_csv(path)
        vx=frame[['T_mN','v_mm_s']].to_numpy(dtype=np.float64)/r.material_posterior.resource['binding']['normalization']['median_reference']
        try:metrics['Validation_RMSE']=float(np.sqrt(np.mean((predict(vx)-frame['mu_target'].to_numpy())**2)))
        except ValueError:metrics['Validation_status']='OUT_OF_DOMAIN_OR_NONFINITE'
    save(out,'NATIVE_PSE_RESULT.json',result)
    save(out,'NATIVE_PSE_EVENTS.json',events)
    save(out,'GPU_RUNTIME.json',dict(GPU=torch.cuda.get_device_name(0),torch=torch.__version__,CUDA=torch.version.cuda,
        requested_device=c['device'],actual_device=result['device'],PSRN_completed=result['counts'].get('evaluate_completed',0),
        peak_allocated=result['GPU_peak_allocated'],peak_reserved=result['GPU_peak_reserved'],
        intraop_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads()))
    save(out,'RUN_METRICS.json',metrics)
    save(out,'RUN_STATUS.json',dict(status=result['search_status'],stop_reason=result['search_status'],
         fit_returned=result['adapter_fit_returned'],actual_method='PSE',
         search_seconds=result['search_seconds'],complete_cycles=result['complete_cycles'],
         BIC_status='NOT_APPLICABLE_NATIVE_PSE_SELECTION',converged=None))
    return 0


def run(config, output, *, validate_only=False, material_task=None, result_sink=None, diagnostic_id=None, diagnostic_seconds=None, frozen_protocol=None, frozen_config_sha=None, synthetic_mode=None, synthetic_seconds=None):
    # Never reuse an existing run directory, including failed runs.
    out = Path(output).resolve()
    if result_sink is None: out.mkdir(parents=True, exist_ok=False)
    token = _RESULT_SINK.set(result_sink)
    reg = None
    try:
        r = (Resources(config, frozen_protocol=frozen_protocol) if material_task is None else
             Resources(config, material_task=material_task,**({'frozen_protocol':frozen_protocol} if frozen_protocol is not None else {}))).validate()
        posterior = r.material_posterior if r.config.get('profile') == '4.2' else FrozenPosterior41(r)
        c = r.config
        if synthetic_mode is not None:
            if c.get('profile') != '4.1' or synthetic_mode not in ('P0', 'P1'):
                raise ValueError('Explicit synthetic P0/P1 profile required')
            if synthetic_seconds is None or not 0 < synthetic_seconds <= c['search_budget_seconds']:
                raise ValueError('Synthetic budget must not exceed the frozen budget')
        if diagnostic_id is not None:
            if not diagnostic_id.startswith('DIAGNOSTIC__') or c.get('profile')!='4.2':
                raise ValueError('Explicit material diagnostic identity required')
            c['scientific_template_id']=c['run_id'];c['run_id']=diagnostic_id
            if diagnostic_seconds is not None:
                if not 0<diagnostic_seconds<=c['search_budget_seconds']:raise ValueError('Bounded diagnostic budget required')
                c['formal_budget_seconds']=c['search_budget_seconds'];c['search_budget_seconds']=diagnostic_seconds
            if getattr(r,'material_config',None) is not None:
                # The constructor uses this separately validated dictionary,
                # not r.config. Keep the diagnostic-only override identical.
                r.material_config={**r.material_config,'run_id':c['run_id'],
                                   'search_budget_seconds':c['search_budget_seconds']}
        save(out, 'RUN_MANIFEST.json', dict(config_path=str(r.config_path), config_SHA256=frozen_config_sha or sha256(r.config_path),
             current_config_file_SHA256=sha256(r.config_path),frozen_SQLite_protocol=frozen_protocol is not None,
             resolved_config_SHA256=hashlib.sha256(json.dumps(c, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
             config=c, resources=r.records, posterior=posterior.binding, python=sys.version,
             PYTHONHASHSEED=os.environ.get('PYTHONHASHSEED'),
             source_SHA256=code_identity(),
             executable=sys.executable, scope=('CONFIG_VALIDATION_ONLY' if validate_only else
                 'SMOKE_TEST' if (synthetic_mode and synthetic_seconds < c['search_budget_seconds']) or diagnostic_seconds is not None else
                 'CURRENT_SOURCE_FROZEN_180S' if synthetic_mode else 'PRODUCTION_RUN'),
             **(dict(actual_search_budget_seconds=synthetic_seconds,pareto_mode=synthetic_mode,
                     historical_source_identity_claimed=False) if synthetic_mode else {}),
             installed_versions={n: importlib.metadata.version(n) for n in
                 ['torch','sympy','symengine','numpy','scipy','numba','deap']}))
        if validate_only:
            save(out, 'RUN_STATUS.json', dict(status='CONFIG_VALIDATED', search_executed=False))
            return 0
        if c.get('profile') == '4.2' and (c.get('status') != 'APPROVED'
                                         or c.get('execution_allowed') is not True):
            raise NotReadyError('Material scientific parameters/search authorization remain unapproved')
        if c.get('profile')=='4.2' and c.get('actual_method')=='pse':
            return run_material_pse(r,out)
        if c.get('profile')=='4.2' and c.get('actual_method','uisr')!='uisr':
            raise NotReadyError('Material method adapter has not passed production admission')
        import numpy as np
        import torch
        from .integration.production import ProductionUISRRegressor
        from .selection.production_bic import SelectionTrain, DEFAULT_SELECTION_PROTOCOL
        from .posterior.gp_posterior import TrainData
        from .posterior.noise_model import NoiseModel
        seed = c['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if c['device'] == 'cuda':
            if not torch.cuda.is_available():
                raise ValueError('Requested CUDA unavailable; CPU fallback is forbidden')
            torch.cuda.manual_seed_all(seed)
        def rng():
            return dict(python=hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
                        numpy=hashlib.sha256(repr(np.random.get_state()).encode()).hexdigest(),
                        torch=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
        initial_rng = rng()
        def checkpoint(model):
            if c.get('output_detail', 'minimal') != 'legacy_detailed':
                return
            table(out, 'CONVERGENCE_TRACE.csv', model.convergence.rows,
                  ['generation','stage','new_pareto_structure_count','total_unique_pareto_structures',
                   'stagnation_count','pareto_size','elapsed_seconds','stop_reason','actual_stop_reason'])
            if c.get('profile') == '4.2':
                from .posterior.material_cache import encode_material_numeric
                save(out, 'CANDIDATE_EVALUATIONS.json',
                     encode_material_numeric(model.candidate_trace, model.dm2.ctx.dps))
            else:
                save(out, 'CANDIDATE_EVALUATIONS.json', model.candidate_trace)
            if model.frozen_frontier_json is not None:
                save_text(out, 'FROZEN_FRONTIER.json', model.frozen_frontier_json)
        material = c.get('profile') == '4.2'
        if material:
            data = posterior.resource['training']
            train_x = data['raw'] / posterior.resource['binding']['normalization']['median_reference']
            train_y = data['y']
            training = SelectionTrain(TrainData(train_x, train_y),
                                     NoiseModel('known_heteroscedastic', u_mu=data['u_mu']),
                                     posterior.binding['Train_SHA256'], posterior.resource_id)
        else:
            train_x, train_y = posterior.arrays['Train_raw'], posterior.arrays['Train_y']
            training = SelectionTrain(TrainData(train_x, train_y),
                                     NoiseModel('known_homoscedastic', sigma=c['noise']['sigma']),
                                     posterior.binding['Train_SHA256'], posterior.resource_id)
        regressor_class = ProductionUISRRegressor
        if synthetic_mode is not None:
            from experiments.section_4_1.runners.production_modes import production_class
            regressor_class = production_class(synthetic_mode)
        reg = regressor_class(variables=c['variables'], token_generator='GP', device=c['device'],
              stage_config=r.stages, token_generator_config=r.token_config, dr_mask_dir=str(r.mask_dir),
              posterior=posterior, lambda_rel=c['lambda_rel'], selection_training=training,
              run_id=c['run_id'], cycle_callback=checkpoint, chunk_size=c['chunk_size'],
              **({'material_config': r.material_config} if material else {}),
              selection_protocol=c.get('selection_protocol',DEFAULT_SELECTION_PROTOCOL))
        X = torch.tensor(train_x, dtype=torch.float32, device=c['device'])
        y = torch.tensor(train_y, dtype=torch.float32, device=c['device']).reshape(-1,1)
        if material:
            save(out,'GPU_RUNTIME.json',dict(GPU=torch.cuda.get_device_name(0),torch=torch.__version__,CUDA=torch.version.cuda,
                requested_device=c['device'],actual_X_device=str(X.device),actual_y_device=str(y.device),
                intraop_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads()))
        log_context = ((out/'RUN_LOG.txt').open('w', encoding='utf-8')
                       if result_sink is None and c.get('output_detail', 'minimal') == 'legacy_detailed'
                       else contextlib.nullcontext(sys.stdout))
        with log_context as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                if synthetic_mode is None:
                    reg.fit(X, y, probe=None, use_threshold=False, real_time_display=False)
                else:
                    reg.fit_fixed_budget(X, y, seconds=synthetic_seconds, probe=None,
                                         use_threshold=False, real_time_display=False)
        if material:
            save(out,'GPU_MEMORY.json',dict(peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
        checkpoint(reg)
        if c.get('output_detail', 'minimal') != 'legacy_detailed':
            table(out, 'CONVERGENCE_TRACE.csv', reg.convergence.rows,
                  ['generation','stage','new_pareto_structure_count','total_unique_pareto_structures',
                   'stagnation_count','pareto_size','elapsed_seconds','stop_reason','actual_stop_reason'])
            if reg.frozen_frontier_json is not None:
                save_text(out, 'FROZEN_FRONTIER.json', reg.frozen_frontier_json)
        selection = reg.final_selection
        save(out, 'BIC_SELECTION.json', selection)
        export_selection(out, selection)
        if synthetic_mode is not None:
            from experiments.section_4_1.runners.paired_selection import export
            if selection.get('status') == 'PASS':
                export(json.loads(reg.frozen_frontier_json), selection, train_x, train_y,
                       c['run_id'], synthetic_mode, sha256(r.config_path), out / 'paired',
                       allowed_root=out, result_sink=_RESULT_SINK.get())
        if material:
            metrics = dict(Train_RMSE=None, Validation_RMSE=None, Test_RMSE=None,
                           Test_status='NOT_AUTHORIZED', model_locked=selection.get('status')=='PASS')
            if selection.get('status')=='PASS':
                metrics['Train_RMSE']=float(np.sqrt(np.mean((reg.predict(train_x)-np.asarray(train_y).reshape(-1))**2)))
                entry=c.get('evaluation_resources',{}).get('validation')
                if entry:
                    import pandas as pd
                    path=Path(entry['path']);path=path if path.is_absolute() else r.root/path
                    if sha256(path)!=entry['sha256']:raise ValueError('Validation SHA mismatch')
                    frame=pd.read_csv(path)
                    vx=frame[['T_mN','v_mm_s']].to_numpy(dtype=np.float64)/posterior.resource['binding']['normalization']['median_reference']
                    try:metrics['Validation_RMSE']=float(np.sqrt(np.mean((reg.predict(vx)-frame['mu_target'].to_numpy(dtype=np.float64))**2)))
                    except ValueError:metrics['Validation_status']='OUT_OF_DOMAIN_OR_NONFINITE'
            save(out,'RUN_METRICS.json',metrics)
        save(out, 'RUN_STATUS.json', dict(status=reg.algorithm_status, stop_reason=reg.search_stop_reason,
             outer_cycles=len(reg.convergence.rows), fit_returned=True,
             initial_RNG=initial_rng, final_RNG=rng(),
             **({'fixed_budget_result': reg.fixed_budget_result} if material or synthetic_mode else {}),
             FULL_ALGORITHM_PASS=reg.algorithm_status=='CONVERGED_BIC_PASS'))
        return 0 if (reg.algorithm_status=='CONVERGED_BIC_PASS' or
                     (material or synthetic_mode) and reg.fixed_budget_result.get('selection_status')=='PASS') else 2
    except NotReadyError as error:
        save(out, 'RUN_STATUS.json', dict(status='NOT_READY', reason=str(error),
             search_executed=False, FULL_ALGORITHM_PASS=False))
        return 3
    except Exception:
        save(out, 'RUN_STATUS.json', dict(status='FAIL', traceback=traceback.format_exc(),
             fit_returned=False, FULL_ALGORITHM_PASS=False))
        return 1
    finally:
        _RESULT_SINK.reset(token)


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else list(argv)
    if arguments and arguments[0] == 'run':
        from .material_user import universal_main
        return universal_main(arguments[1:])
    if arguments and arguments[0] == 'synthetic':
        from .reproduce import main as synthetic_main
        return synthetic_main(arguments[1:])
    if arguments and arguments[0] == 'material':
        from .material_user import main as material_main
        return material_main(arguments[1:])
    if arguments and arguments[0] in ('material-results','material-test'):
        from .material_results import main as material_results_main
        return material_results_main(arguments)
    p = argparse.ArgumentParser(description='UISR frozen-resource production wrapper')
    p.add_argument('--config', required=True)
    p.add_argument('--output')
    p.add_argument('--result-database')
    p.add_argument('--protocol-id')
    p.add_argument('--task-id')
    p.add_argument('--validate-only', action='store_true', help='Verify resources; do not start search or BIC')
    p.add_argument('--material', choices=['CR2O3', 'PU'])
    p.add_argument('--method', choices=['UISR', 'PSE', 'PySR', 'gplearn', 'Bingo'])
    p.add_argument('--condition', choices=['FULL', 'SAMPLE70', 'SAMPLE40', 'NOISE050', 'NOISE100', 'NOISE200', '70PCT', '40PCT', 'NOISE_05', 'NOISE_10', 'NOISE_20'])
    p.add_argument('--data-id', choices=['D01'])
    p.add_argument('--seed', type=int)
    args = p.parse_args(argv)
    task = dict(material=args.material, method=args.method, condition=args.condition,
                data_id=args.data_id, seed=args.seed)
    if any(v is not None for v in task.values()):
        if any(v is None for v in task.values()):
            p.error('Material tasks require --material --method --condition --data-id --seed together')
    else:
        task = None
    if args.result_database:
        if not args.protocol_id or not args.task_id or task is None or args.validate_only:
            p.error('Database execution requires protocol/task IDs and all material selectors')
        from .material_queue import execute_one
        return execute_one(args.result_database, args.protocol_id, args.task_id,
                           args.config, task)
    if task is not None:
        aliases={'70PCT':'SAMPLE70','40PCT':'SAMPLE40','NOISE_05':'NOISE050','NOISE_10':'NOISE100','NOISE_20':'NOISE200'}
        task['condition']=aliases.get(task['condition'],task['condition'])
    if not args.output: p.error('--output or --result-database required')
    return run(args.config, args.output, validate_only=args.validate_only, material_task=task)


if __name__ == '__main__':
    raise SystemExit(main())
