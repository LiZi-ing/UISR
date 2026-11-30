"""Explicit, hash-verified data resources. No fitting, search or path discovery."""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import yaml

from .integration.posterior41 import BoundPosterior41


class ResourceError(ValueError):
    pass


class NotReadyError(ResourceError):
    pass


MATERIAL_GP_TOKENS = ('Add', 'Sub', 'Mul', 'Div', 'N2', 'Sqrt', 'Log', 'Exp')
MATERIAL_PSRN_OPERATORS = ('Add', 'Sub', 'Mul', 'Div', 'Pow2', 'Sqrt', 'Log', 'Exp')


def material_token_configuration(source, configured_tokens):
    """Use the native GP vocabulary, preserving all genetic/fitness settings.

    Preparing a vocabulary does not approve exponent semantics or admit a run.
    """
    if list(configured_tokens) != list(MATERIAL_GP_TOKENS):
        raise ResourceError('Material GP requires the exact Physics vocabulary')
    result = json.loads(json.dumps(source))
    result['GP']['base']['tokens'] = list(configured_tokens)
    # General Pow is absent, so its experimental type machinery is inactive.
    result['GP']['base']['power_exponent_policy'] = None
    result['GP']['base']['material_operator_set'] = 'EIGHTOPS_V3'
    return result


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def select_material_profile(protocol, *, material, method, condition, data_id, seed):
    """Resolve one explicit task in memory; never grant scientific authorization."""
    materials = {'CR2O3': 'Cr2O3', 'PU': 'PU'}
    conditions = {'FULL': 'Full', 'SAMPLE70': '70%', 'SAMPLE40': '40%',
                  'NOISE050': 'Noise0.5', 'NOISE100': 'Noise1.0', 'NOISE200': 'Noise2.0'}
    if protocol.get('protocol_id') != 'MATERIAL_V1':
        raise ResourceError('Material selection requires MATERIAL_V1')
    if material not in materials or condition not in conditions or data_id != 'D01':
        raise ResourceError('Unsupported material, condition or data version')
    if method not in {'UISR', 'PSE', 'PySR', 'gplearn', 'Bingo'}:
        raise ResourceError('Unsupported material method')
    if seed not in protocol['proposals_NOT_APPROVED']['search_seeds']:
        raise ResourceError('Seed is not declared by the material protocol')
    matches = [v for v in protocol.get('full_runtime_profiles', {}).values()
               if v.get('material') == materials[material]
               and v.get('condition') == conditions[condition]
               and v.get('actual_method', '').lower() == method.lower()
               and v.get('seed') == seed]
    if len(matches) != 1:
        raise NotReadyError('Exactly one declared resource-bound runtime profile required; '
                            'missing conditions/methods cannot fall back to Full/UISR')
    # Deep copy prevents task resolution from mutating the frozen protocol.
    c = json.loads(json.dumps(matches[0]))
    task_prefix = protocol.get('task_identity', {}).get('prefix', 'M4_V1')
    if task_prefix not in ('M4_V1', 'M4_PHYSICS_V2', 'M4_EIGHTOPS_V3'):
        raise ResourceError('Unsupported material task version')
    c['run_id'] = f'{task_prefix}__{material}__{method.upper()}__{condition}__{data_id}__S{seed:03d}'
    c['data_id'] = data_id
    c['scientific_task_id'] = c['run_id']
    scope = protocol.get('approved_task_scope', {})
    explicitly_approved = (scope.get('status') == 'APPROVED'
                           and c['run_id'] in scope.get('scientific_task_ids', []))
    if not explicitly_approved and (protocol.get('status') != 'APPROVED' or protocol.get('execution_allowed') is not True):
        c['status'] = 'PROPOSED_NOT_EXECUTABLE'
        c['execution_allowed'] = False
    return c


class Resources:
    def __init__(self, config_path, *, material_task=None, frozen_protocol=None):
        self.config_path = Path(config_path).resolve(strict=True)
        self.config = (json.loads(self.config_path.read_text(encoding='utf-8')) if frozen_protocol is None
                       else json.loads(json.dumps(frozen_protocol)))
        if material_task is not None:
            self.config = select_material_profile(self.config, **material_task)
        if self.config.get('schema_version') != 1:
            raise ResourceError('Unsupported configuration schema')
        root = Path(self.config['resource_root'].replace('\\', '/'))
        self.root = (root if root.is_absolute() else self.config_path.parent / root).resolve()
        self.records = {}

    def file(self, name):
        try:
            entry = self.config['resources'][name]
        except KeyError as e:
            raise ResourceError('Missing explicit resource entry: ' + name) from e
        relative = Path(entry['path'].replace('\\', '/'))
        path = (relative if relative.is_absolute() else self.root / relative).resolve(strict=True)
        if not relative.is_absolute() and not path.is_relative_to(self.root):
            raise ResourceError('Relative resource escapes resource_root: ' + name)
        expected = entry['sha256']
        if not isinstance(expected, str) or not re.fullmatch('[0-9a-f]{64}', expected):
            raise ResourceError('Explicit lower-case SHA256 required: ' + name)
        actual = sha256(path)
        if actual != expected:
            raise ResourceError('SHA256 mismatch: ' + name)
        self.records[name] = dict(path=str(path), expected_SHA256=expected, actual_SHA256=actual)
        return path

    def json(self, name):
        return json.loads(self.file(name).read_text(encoding='utf-8'))

    def validate(self):
        c = self.config
        if c.get('profile') == '4.2':
            if (c.get('operator_contract_id') != 'MATERIAL_EIGHTOPS_V3'
                    or c.get('operator_resource_status') != 'VERIFIED_EIGHTOPS_MASKS'):
                raise NotReadyError('Material eight-operator configuration and matching masks are not verified')
            if (c.get('kernel') != 'Matern32' or c.get('noise', {}).get('mode') != 'known_heteroscedastic'
                    or c.get('noise', {}).get('column') != 'u_mu'):
                raise ResourceError('4.2 requires Matern32 and per-row known uncertainty')
            required = {'train','cache','stages','token_config'}
            if (not required.issubset(c.get('resources', {})) or not c.get('mask_resources')
                    or not set(c['mask_resources']).issubset(c['resources'])):
                raise NotReadyError('Explicit material Train/cache/stage/token/mask resources are not configured')
            from .posterior.material_cache import inject_material_posterior
            self.material_config = {**c, 'resource_root': str(self.root)}
            self.material_posterior = inject_material_posterior(self.material_config, c.get('lambda_rel'))
            if (sha256(self.file('train')) != c['Train_SHA256']
                    or sha256(self.file('cache')) != c['cache_sha256']):
                raise ResourceError('Material declared resources differ from cache binding')
        else:
            if c.get('profile') != '4.1' or c.get('kernel') != 'RBF':
                raise ResourceError('4.1 requires explicit RBF profile; no kernel fallback')
            if c.get('noise', {}).get('mode') != 'known_homoscedastic':
                raise ResourceError('4.1 requires known_homoscedastic sigma')
        if c.get('variables') != ['x0', 'x1']:
            raise ResourceError('Current production BIC supports explicit original x0/x1 coordinates only')
        if c.get('convergence') != {'minimum': 5, 'patience': 3}:
            raise ResourceError('Production convergence contract is frozen at 5/3')
        for name in c['resources']:
            self.file(name)
        stages = self.json('stages')
        if c.get('profile') == '4.2':
            # Explicit material-only override; the referenced original stage
            # resource and every 4.1 path remain unchanged and hash verified.
            if c.get('material_stage_operators') != list(MATERIAL_PSRN_OPERATORS):
                raise ResourceError('Explicit full material stage vocabulary required')
            stages = json.loads(json.dumps(stages))
            stages['default']['operators'] = list(MATERIAL_PSRN_OPERATORS)
            for stage in stages['stages']:
                stage['operators'] = list(MATERIAL_PSRN_OPERATORS)
        masks = []
        for stage in stages['stages']:
            s = {**stages['default'], **stage}
            allowed = (set(MATERIAL_PSRN_OPERATORS) if c.get('profile') == '4.2' else
                       {'Add','Mul','SemiSub','SemiDiv','Identity','Sin','Cos','Exp','Log'})
            if not s['operators'] or any(op not in allowed for op in s['operators']):
                raise ResourceError('Only approved native streaming operators are accepted')
            if c.get('profile') == '4.2' and s['operators'] != list(MATERIAL_PSRN_OPERATORS):
                raise ResourceError('Material stages must use the complete exact Physics operator set')
            name = f"3_{s['n_psrn_inputs']}_[{'_'.join(s['operators'])}]_mask.npy"
            found = [self.file(key) for key in c['mask_resources']
                     if self.file(key).name == name]
            if len(found) != 1:
                raise ResourceError('Exactly one declared stage mask required: ' + name)
            masks.append(found[0])
        if len({p.parent for p in masks}) != 1:
            raise ResourceError('Native engine requires one explicit stage mask directory')
        self.mask_dir = masks[0].parent
        self.stages = stages
        self.token_config = yaml.safe_load(self.file('token_config').read_text(encoding='utf-8'))
        if not isinstance(self.token_config, dict) or 'GP' not in self.token_config:
            raise ResourceError('Explicit GP token configuration required')
        if c.get('profile') == '4.2':
            self.token_config = material_token_configuration(self.token_config, c.get('material_gp_tokens', []))
        return self


class FrozenPosterior41(BoundPosterior41):
    """Original frozen-array binding with explicit paths, reusing data verification."""
    def __init__(self, resources):
        r = resources
        cfg = r.json('gp_config')
        cert = r.json('gp_certificate')
        unsigned = {k: v for k, v in cfg.items() if k != 'config_sha256'}
        config_sha = hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        train_sha = r.records['train']['actual_SHA256']
        if cfg['config_sha256'] != config_sha or cert['config_sha256'] != config_sha:
            raise ResourceError('Historical config certificate mismatch')
        if cfg['Train_SHA256'] != train_sha or cert['Train_SHA256'] != train_sha:
            raise ResourceError('Train identity mismatch')
        if cert['status'] != 'PASS' or cfg['kernel'] != 'RBF' or cfg['run_id'] != cert['run_id']:
            raise ResourceError('Unverified/mismatched frozen RBF posterior')
        file = r.file('posterior')
        array_sha = sha256(file)
        if cert['output_SHA256'] != array_sha:
            raise ResourceError('Posterior certificate mismatch')
        with np.load(file, allow_pickle=False) as a:
            arrays = {k: np.array(a[k], copy=True, dtype=np.float64) for k in
                      ['Train_raw', 'Train_y', 'query_raw', 'query_normalized', 'mean', 'covariance']}
        q = arrays['query_raw']; n = cfg['normalization']
        z = (q - n['external_saved_StandardScaler_mean']) / n['external_saved_StandardScaler_scale']
        if not np.array_equal(q, np.asarray(cfg['query'])) or not np.array_equal(z, arrays['query_normalized']):
            raise ResourceError('Query/normalization mismatch')
        # Explicit original Train columns only; do not infer or synthesize row IDs.
        train_path = r.file('train')
        with train_path.open(encoding='utf-8-sig') as f:
            if f.readline().strip().split(',') != ['x0', 'x1', 'y', 'u']:
                raise ResourceError('Expected explicit x0,x1,y,u Train header')
        train = np.loadtxt(train_path, delimiter=',', skiprows=1, dtype=np.float64)
        if train.shape != (len(arrays['Train_y']), 4):
            raise ResourceError('Expected aligned x0,x1,y,u Train rows')
        if not np.array_equal(train[:, :2], arrays['Train_raw']) or not np.array_equal(train[:, 2], arrays['Train_y'].reshape(-1)):
            raise ResourceError('Train file rows differ from frozen GP Train')
        if r.config['noise']['sigma'] != cfg['sigma']:
            raise ResourceError('Known sigma mismatch')
        if not np.all(train[:, 3] == cfg['sigma']):
            raise ResourceError('Train uncertainty column differs from known sigma')
        for a in arrays.values():
            a.setflags(write=False)
        self.arrays = arrays; self.config = cfg; self.query = q
        self.mean = arrays['mean']; self.covariance = arrays['covariance']
        self.query_id = hashlib.sha256(np.asarray(q, dtype='<f8', order='C').tobytes()).hexdigest()
        self.resource_id = hashlib.sha256((array_sha + config_sha + train_sha).encode()).hexdigest()
        self.binding = dict(run_id=cfg['run_id'], Train_SHA256=train_sha, query_SHA256=self.query_id,
                            resource_id=self.resource_id, array_path=str(file), array_SHA256=array_sha,
                            config_SHA256=config_sha, kernel_class='RBFKernel',
                            variance_amplitude=cfg['amplitude_variance'], ARD_lengths=cfg['length_scales'],
                            normalization=n, Query_order='exact saved order',
                            mean_shape=list(self.mean.shape), covariance_shape=list(self.covariance.shape))
