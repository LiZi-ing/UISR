"""Thin, fresh-output Section 4.1 orchestration; no scientific search code."""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import traceback

from .resources import Resources, FrozenPosterior41, sha256


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def resolve(args):
    if args.repository is not None:
        root = Path(args.repository).resolve()
    else:
        candidates = [Path.cwd(), *Path.cwd().parents]
        root = next((p for p in candidates if
                     (p/'configs/section_4_1/SYNTHETIC_PUBLIC.json').is_file()),None)
        if root is None:
            raise ValueError('Use --repository to select the extracted frozen input repository')
    config = root / 'configs/section_4_1/SYNTHETIC_PUBLIC.json'
    spec = json.loads(config.read_text(encoding='utf-8'))
    group = f'{args.dataset}_{args.noise}_{args.replicate}'
    if (spec.get('organization') != 'PUBLIC_PARAMETERIZED_4_1_V1'
            or args.seed not in spec['search_seeds'] or args.mode not in ('P0','P1')
            or group not in spec['groups']):
        raise ValueError('Unsupported frozen synthetic condition')
    resolved = json.loads(json.dumps(spec['common']))
    resolved.update(spec['groups'][group])
    resolved.update(run_id=group+f'_SEED{args.seed:03d}_UISR', seed=args.seed)
    resources = Resources(config, frozen_protocol=resolved).validate()
    posterior = FrozenPosterior41(resources)
    if resources.config['search_budget_seconds'] != 180:
        raise ValueError('Expected frozen FIXED_BUDGET_V1 180-second configuration')
    return root, config, resources, posterior


def frozen_test(args,root,resources):
    import numpy as np
    spec = json.loads((root/'configs/section_4_1/SYNTHETIC_PUBLIC.json').read_text(encoding='utf-8'))
    binding = spec['tests'][args.dataset]
    test = root/binding['path']
    if sha256(test) != binding['sha256']:
        raise ValueError('Frozen Test50 SHA mismatch')
    return np.loadtxt(test, delimiter=',', skiprows=1), sha256(test)


def evaluate_saved(db, args, root, resources, posterior):
    """Evaluate only the already locked same-pool selections; never refit."""
    import numpy as np
    from .selection.safe_ast_evaluator import evaluate_ast
    values,test_sha = frozen_test(args,root,resources)
    result = dict(Test_SHA256=test_sha, Test_used_for_selection=False, selectors={})
    for selector in ('MSE','BIC'):
        record = db.execute('SELECT payload FROM documents WHERE name=?', ('paired/'+selector+'.json',)).fetchone()
        if record is None:continue
        selected = json.loads(record[0])['ranking'][0]
        try:
            prediction = np.broadcast_to(evaluate_ast(ast.parse(selected['expression'],mode='eval'),
                         {'x0':values[:,0], 'x1':values[:,1]}),values[:,2].shape)
            if not np.isfinite(prediction).all():raise ValueError('Nonfinite Test prediction')
            result['selectors'][selector] = dict(candidate_id=selected['candidate_id'],
                expression=selected['expression'], Train_RMSE=float(np.sqrt(selected['MSE'])),
                Test_RMSE=float(np.sqrt(np.mean((values[:,2]-prediction)**2))), status='PASS')
        except ValueError as error:
            result['selectors'][selector] = dict(status='OUT_OF_DOMAIN_OR_NONFINITE',reason=str(error))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository',
                   help='Public repository containing the frozen Section 4.1 inputs')
    p.add_argument('--dataset', choices=['F1_LINEAR', 'F2_INTERACTION'], required=True)
    p.add_argument('--noise', choices=['S002', 'S005', 'S010'], default='S002')
    p.add_argument('--replicate', choices=['R01', 'R02', 'R03'], default='R01')
    p.add_argument('--seed', type=int, choices=[7,27,47,57,67,77], default=7)
    p.add_argument('--mode', choices=['P0', 'P1'], default='P1')
    p.add_argument('--method', choices=['uisr'], default='uisr')
    p.add_argument('--output', required=True, help='New directory, never an existing run')
    p.add_argument('--validate-only', action='store_true')
    p.add_argument('--smoke-seconds', type=float, help='Shortened SMOKE_TEST only; no formal claim')
    p.add_argument('--native-child', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.smoke_seconds is not None and not 0 < args.smoke_seconds < 180:
        p.error('Smoke budget must be positive and shorter than 180 seconds')
    if not args.native_child and os.environ.get('PYTHONHASHSEED') != str(args.seed):
        forwarded = list(sys.argv[1:] if argv is None else argv)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED=str(args.seed))
        return subprocess.call([sys.executable, '-B', '-m', 'uisr.reproduce', *forwarded, '--native-child'], env=env)
    root, config, resources, posterior = resolve(args)
    out = Path(args.output).resolve()
    # Only a new output location is ever opened writable.
    if out == root or out.is_relative_to(root/'experiments') or out.is_relative_to(root/'data'):
        p.error('Choose a new output outside frozen experiments/data (e.g. ./runs/f1)')
    out.mkdir(parents=True, exist_ok=False)
    db = sqlite3.connect(out/'results.sqlite3')
    db.execute('CREATE TABLE documents(name TEXT PRIMARY KEY,sha256 TEXT NOT NULL,payload TEXT NOT NULL)')
    def save(name, value):
        from .cli import clean
        payload = json.dumps(clean(value), sort_keys=True, allow_nan=False)
        with db:
            db.execute('INSERT INTO documents VALUES(?,?,?)', (name, hashlib.sha256(payload.encode()).hexdigest(), payload))
    from .cli import code_identity, run
    # Include orchestration code as well as the scientific packages.
    sources = code_identity()
    for source in sorted((root/'experiments/section_4_1/runners').glob('*.py')):
        sources[source.relative_to(root).as_posix()] = sha256(source)
    save('RELEASE_RUN', dict(identity='CURRENT_PUBLIC_SOURCE_NOT_HISTORICAL_FREEZE',
         release_run_id='PUBLIC_SOURCE__'+args.method+'__'+args.mode+'__'+resources.config['run_id']+'__'+digest(sources)[:16],
         scope='SMOKE_TEST' if args.smoke_seconds else 'FROZEN_180S_REPRODUCTION',
         method=args.method, mode=args.mode, seed=args.seed, config=str(config), config_SHA256=sha256(config),
         resources=resources.records, source_SHA256=sources, source_identity=digest(sources),
         budget_seconds=args.smoke_seconds or 180, resolved_config=resources.config,
         resolved_config_SHA256=digest(resources.config)))
    try:
        import torch
        from experiments.section_4_1.runners.runtime_timing import StageMonitor
        monitor = StageMonitor()
        if not args.validate_only:
            from model.token_generator.gp import GP_TokenGenerator
            from model.token_generator.GP.model.pipeline import Pipeline
            from .integration import production
            from .integration.dm2_pareto import DM2ParetoRegressor
            from experiments.section_4_1.runners.production_modes import production_class
            from pse_streaming import adapter
            torch.set_num_threads(20); torch.set_num_interop_threads(20)
            monitor.timed(GP_TokenGenerator,'step','GP_generation_CPU')
            monitor.timed(adapter,'evaluate','PSRN_Topk_CUDA0',True)
            monitor.timed(DM2ParetoRegressor if args.mode=='P1' else production_class('P0'),
                          'pareto_update_and_check','Pareto_and_candidate_CPU')
            monitor.timed(Pipeline,'use_psrn_reward_expressions_to_update','Feedback_genetics_CPU')
            monitor.timed(production,'select_frontier','BIC_TRF_Jacobian_CPU')
        try:
            code = run(config, out, validate_only=args.validate_only, result_sink=save,
                       synthetic_mode=args.mode, synthetic_seconds=args.smoke_seconds or 180,
                       frozen_protocol=resources.config)
        finally:
            monitor.restore()
            save('STAGE_OBSERVATIONS', dict(samples=monitor.samples,
                 GPU=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                 torch=torch.__version__, timing='Nested wall timings, not additive'))
        if not args.validate_only:
            save('LOCKED_SELECTION_METRICS', evaluate_saved(db,args,root,resources,posterior))
        print(json.dumps(dict(output=str(out/'results.sqlite3'), exit_code=code)))
        return code
    except Exception:
        save('ERROR', dict(traceback=traceback.format_exc()))
        raise
    finally:
        db.close()


if __name__ == '__main__':
    raise SystemExit(main())
