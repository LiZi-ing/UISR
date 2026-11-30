"""Read frozen material data without pickle object execution or GP rebuilding.

This is a data-only reader and opt-in high-precision candidate service, not a
material search authorization. Matrix encodings stay exact. The existing
float64 production class is never patched or silently used for these matrices.
"""
import csv
import hashlib
import json
import math
import pickletools
from pathlib import Path

import numpy as np
import pandas as pd


class MaterialCacheError(ValueError):
    pass


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_data_pickle(path, expected_sha256):
    raw = Path(path).read_bytes()
    if len(raw) > 128 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise MaterialCacheError('Cache size/SHA mismatch')
    stack, memo, mark = [], {}, object()

    def items():
        at = len(stack) - 1
        while at >= 0 and stack[at] is not mark:
            at -= 1
        if at < 0:
            raise MaterialCacheError('Missing data mark')
        values = stack[at + 1:]
        del stack[at:]
        return values

    stopped = False
    for count, (op, arg, position) in enumerate(pickletools.genops(raw)):
        if count > 20_000_000:
            raise MaterialCacheError('Opcode limit')
        name = op.name
        if name in ('PROTO', 'FRAME'):
            if name == 'PROTO' and arg != 5:
                raise MaterialCacheError('Only the frozen protocol5 schema is admitted')
        elif name == 'MARK':
            stack.append(mark)
        elif name in ('BININT', 'BININT1', 'BININT2', 'LONG1', 'LONG4',
                      'BINFLOAT', 'SHORT_BINUNICODE', 'BINUNICODE', 'BINUNICODE8'):
            stack.append(arg)
        elif name in ('BYTEARRAY8', 'BINBYTES', 'SHORT_BINBYTES', 'BINBYTES8'):
            stack.append(bytes(arg))
        elif name == 'NONE':
            stack.append(None)
        elif name in ('NEWTRUE', 'NEWFALSE'):
            stack.append(name == 'NEWTRUE')
        elif name == 'EMPTY_DICT':
            stack.append({})
        elif name == 'EMPTY_LIST':
            stack.append([])
        elif name == 'EMPTY_TUPLE':
            stack.append(())
        elif name == 'MEMOIZE':
            memo[len(memo)] = stack[-1]
        elif name in ('BINGET', 'LONG_BINGET'):
            stack.append(memo[arg])
        elif name == 'TUPLE':
            stack.append(tuple(items()))
        elif name in ('TUPLE1', 'TUPLE2', 'TUPLE3'):
            size = int(name[-1]); values = tuple(stack[-size:])
            del stack[-size:]; stack.append(values)
        elif name == 'APPENDS':
            values = items()
            if type(stack[-1]) is not list:
                raise MaterialCacheError('Not a data list')
            stack[-1].extend(values)
        elif name == 'APPEND':
            value = stack.pop()
            if type(stack[-1]) is not list:
                raise MaterialCacheError('Not a data list')
            stack[-1].append(value)
        elif name == 'SETITEMS':
            values = items()
            if type(stack[-1]) is not dict or len(values) % 2:
                raise MaterialCacheError('Not a data dictionary')
            for i in range(0, len(values), 2):
                key = values[i]
                if type(key) not in (str, int):
                    raise MaterialCacheError('Unsupported data key')
                if key in stack[-1]:
                    raise MaterialCacheError('Duplicate data key')
                stack[-1][key] = values[i + 1]
        elif name == 'SETITEM':
            value,key=stack.pop(),stack.pop()
            if type(stack[-1]) is not dict or type(key) not in (str,int) or key in stack[-1]:
                raise MaterialCacheError('Invalid data dictionary entry')
            stack[-1][key]=value
        elif name == 'STACK_GLOBAL':
            symbol, module = stack.pop(), stack.pop()
            if (module, symbol) not in {('numpy', 'dtype'),
                                      ('numpy.core.numeric', '_frombuffer')}:
                raise MaterialCacheError('Executable/global object not allowed')
            stack.append(('DATA_TOKEN', module, symbol))
        elif name == 'REDUCE':
            args, token = stack.pop(), stack.pop()
            if token == ('DATA_TOKEN', 'numpy', 'dtype'):
                if args != ('f8', False, True):
                    raise MaterialCacheError('Unexpected dtype descriptor')
                stack.append({'DATA_DTYPE': 'f8', 'state': None})
            elif token == ('DATA_TOKEN', 'numpy.core.numeric', '_frombuffer'):
                buffer, dtype, shape, order = args
                if (type(buffer) is not bytes or type(dtype) is not dict
                        or dtype != {'DATA_DTYPE': 'f8', 'state': (3, '<', None, None, None, -1, -1, 0)}
                        or type(shape) is not tuple or not 1 <= len(shape) <= 2
                        or any(type(n) is not int or n <= 0 for n in shape)
                        or order not in ('C','F') or math.prod(shape) * 8 != len(buffer)):
                    raise MaterialCacheError('Unexpected raw array descriptor')
                value = np.frombuffer(buffer, dtype='<f8').reshape(shape,order=order).copy()
                if not np.all(np.isfinite(value)):
                    raise MaterialCacheError('Nonfinite raw array')
                value.setflags(write=False); stack.append(value)
            else:
                raise MaterialCacheError('No incoming callable is ever executed')
        elif name == 'BUILD':
            state = stack.pop(); value = stack[-1]
            if (type(value) is not dict or value != {'DATA_DTYPE': 'f8', 'state': None}
                    or state != (3, '<', None, None, None, -1, -1, 0)):
                raise MaterialCacheError('Object BUILD not permitted')
            value['state'] = state
        elif name == 'STOP':
            if len(stack) != 1 or type(stack[0]) is not dict or position != len(raw) - 1:
                raise MaterialCacheError('Unexpected root/trailing data')
            stopped = True
        else:
            raise MaterialCacheError('Unsupported pickle opcode: ' + name)
    if not stopped:
        raise MaterialCacheError('Incomplete data stream')
    return stack[0]


def load_material_train(path, expected_sha256, normalization):
    path = Path(path)
    if digest(path) != expected_sha256:
        raise MaterialCacheError('Train SHA mismatch')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or list(rows[0]) != ['T_mN', 'v_mm_s', 'mu_target', 'u_mu']:
        raise MaterialCacheError('Material columns/order mismatch')
    # Match the frozen numerical stack's CSV parser, not a new float conversion.
    # The subsequent cached y/alpha comparisons are exact, never tolerance-based.
    if pd.__version__ != '1.5.3':
        raise MaterialCacheError('Frozen material CSV parser requires pandas1.5.3')
    values = pd.read_csv(path).to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values[:, 3] <= 0):
        raise MaterialCacheError('Invalid material values/uncertainties')
    raw, y, uncertainty = values[:, :2], values[:, 2], values[:, 3]
    reference = np.asarray(normalization['median_reference'])
    scaled = raw / reference
    if not (np.allclose(np.median(raw, axis=0), reference)
            and np.allclose(scaled.mean(axis=0), normalization['center'])
            and np.allclose(scaled.std(axis=0), normalization['scale'])):
        raise MaterialCacheError('Train-only normalization binding mismatch')
    return dict(row_ids=[expected_sha256 + '::row::' + str(i) for i in range(len(rows))],
                raw=raw, y=y, u_mu=uncertainty,
                GP_X=(scaled - normalization['center']) / normalization['scale'],
                Train_SHA256=expected_sha256, row_index_base=0)


def load_full_material_cache(project_root, material):
    root = Path(project_root)
    manifests = json.loads((root/'data/section_4_2/CACHE_MANIFEST.json').read_text())
    bindings = json.loads((root/'data/section_4_2/KERNEL_NORMALIZATION_BINDING.json').read_text())
    entry = next(x for x in manifests if x['material'] == material)
    binding = next(x for x in bindings if x['material'] == material)
    if not entry['GP_reuse_allowed'] or entry['GP_rebuild_allowed']:
        raise MaterialCacheError('Unexpected authorization contract')
    train = load_material_train(root/'experiments/section_4_2/data'/material/'train.csv',
                                binding['Train_SHA256'], binding['normalization'])
    cache = read_data_pickle(root/entry['path'], entry['sha256'])
    if cache.get('kernel_type') != 'MATERN32':
        raise MaterialCacheError('Actual cached kernel identity mismatch')
    frozen = cache['frozen']
    if not (np.array_equal(np.asarray(frozen['X']), train['raw'] / binding['normalization']['median_reference'])
            and np.array_equal(np.asarray(frozen['y']), train['y'])
            and np.array_equal(np.asarray(frozen['alpha']), train['u_mu'] ** 2)
            and np.array_equal(np.asarray(frozen['query']), cache['query'])
            and frozen['amplitude'] == binding['amplitude_variance']
            and np.array_equal(frozen['length_scales'], binding['length_scale'])
            and np.array_equal(frozen['scaler_mean'], binding['normalization']['center'])
            and np.array_equal(frozen['scaler_scale'], binding['normalization']['scale'])):
        raise MaterialCacheError('Cache/Full Train/order/noise/kernel identity mismatch')
    count = len(cache['query'])
    if cache['query'].shape != (count, 2):
        raise MaterialCacheError('Query shape mismatch')
    for name, shape in {'mean': (count, 1), 'covariance': (count, count),
                        'reference_mean': (count, 1), 'reference_covariance': (count, count)}.items():
        matrix = cache['_matrices'][name]
        if (matrix.get('__MP_MATRIX_V1__') is not True
                or (matrix['rows'], matrix['cols']) != shape
                or len(matrix['data']) != math.prod(shape)):
            raise MaterialCacheError('Encoded posterior matrix shape mismatch')
        for value in matrix['data']:
            if (type(value) is not tuple or len(value) != 4
                    or any(type(x) is not int for x in value)
                    or value[0] not in (0, 1) or value[1] < 0
                    or value[3] < 0 or value[1].bit_length() != value[3]):
                raise MaterialCacheError('Invalid/nonfinite exact mpf tuple')
    # Exact integers/tuples in __MP_MATRIX_V1__ encodings remain unconverted.
    return dict(cache=cache, training=train, binding=binding, cache_sha256=entry['sha256'],
                query_sha256=hashlib.sha256(cache['query'].tobytes(order='C')).hexdigest(),
                scope='FULL_TRAIN_ONLY', GP_rebuilt=False, precision_preserved=True)


def get_posterior(resource, query_sha256):
    if query_sha256 != resource['query_sha256']:
        raise MaterialCacheError('Unknown Query/order identity; no new prediction is permitted')
    cache = resource['cache']
    return dict(query=cache['query'], query_sha256=query_sha256,
                mean_encoded=cache['_matrices']['mean'],
                covariance_encoded=cache['_matrices']['covariance'],
                reference_mean_encoded=cache['_matrices']['reference_mean'],
                reference_covariance_encoded=cache['_matrices']['reference_covariance'],
                precision_digits=cache['precision'], reference_precision_digits=cache['reference_precision'])


def production_posterior(resource, *, lambda_rel=None, reference=False):
    """Explicit high-precision candidate service; never a float64 substitute.

    Material search authorization is separate. No global production classes are
    monkey-patched, and this object must not be passed to the float64 constructor.
    """
    if lambda_rel is None:
        raise MaterialCacheError('An explicit material lambda_rel decision is required')
    return MaterialDM2(resource, lambda_rel=lambda_rel, reference=reference)


def inject_material_posterior(config, lambda_rel, supplied=None):
    """Explicit production opt-in; neither this function nor evaluation approves fit."""
    user_data = config.get('resource_scope') == 'USER_SUPPLIED_TRAIN'
    if (config.get('profile') != '4.2' or
            (config.get('material') not in ('Cr2O3', 'PU') and not
             (user_data and config.get('material') == 'USER'))
            or config.get('candidate_coordinates') != 'TRAIN_MEDIAN_NORMALIZED'
            or config.get('lambda_rel') is None or config['lambda_rel'] != lambda_rel):
        raise MaterialCacheError('Explicit material profile/coordinates/lambda binding required')
    root = Path(config['resource_root'])
    if not root.is_absolute():
        raise MaterialCacheError('Resolve the material resource root before construction')
    if supplied is None:
        if config.get('condition','Full')=='Full' and not user_data:
            resource = load_full_material_cache(root, config['material'])
        else:
            if config.get('status')!='APPROVED' or not config.get('condition_GP_authorized'):
                raise MaterialCacheError('Condition GP is not approved')
            entries=config['resources']
            train_path=root/entries['train']['path'];cache_path=root/entries['cache']['path']
            training=load_material_train(train_path,config['Train_SHA256'],config['normalization'])
            cache=read_data_pickle(cache_path,config['cache_sha256']);frozen=cache['frozen']
            if cache.get('kernel_type')!='MATERN32' or not cache.get('fit_metadata',{}).get('condition_Train_only'):
                raise MaterialCacheError('Unverified condition GP kernel/fit')
            if (not np.array_equal(frozen['X'],training['raw']/config['normalization']['median_reference'])
                    or not np.array_equal(frozen['y'],training['y'])
                    or not np.array_equal(frozen['alpha'],training['u_mu']**2)
                    or not np.array_equal(frozen['query'],frozen['X'])):
                raise MaterialCacheError('Condition data/Query identity mismatch')
            qsha=hashlib.sha256(cache['query'].tobytes(order='C')).hexdigest()
            resource=dict(cache=cache,training=training,binding=dict(material=config['material'],normalization=config['normalization']),
                          cache_sha256=digest(cache_path),query_sha256=qsha,scope='CONDITION_TRAIN_ONLY',precision_preserved=True)
    else:
        if not isinstance(supplied, MaterialDM2):
            raise MaterialCacheError('Only a verified material posterior service can be reused')
        resource = supplied.resource
        if (resource['binding']['material'] != config['material']
                or digest(root/config['resources']['cache']['path']) != resource['cache_sha256']
                or digest(root/config['resources']['train']['path']) != resource['training']['Train_SHA256']
                or supplied.ctx.dps != resource['cache']['precision']):
            raise MaterialCacheError('Supplied material service/source identity mismatch')
    if (config.get('Train_SHA256') != resource['training']['Train_SHA256']
            or config.get('cache_sha256') != resource['cache_sha256']
            or config.get('query_sha256') != resource['query_sha256']):
        raise MaterialCacheError('Production material resource identity mismatch')
    if supplied is not None:
        if supplied.lambda_rel != supplied.ctx.mpf(str(lambda_rel)):
            raise MaterialCacheError('Supplied regularization differs from configuration')
        supplied.operator_contract_id = config.get('operator_contract_id')
        return supplied
    service = production_posterior(resource, lambda_rel=lambda_rel)
    service.operator_contract_id = config.get('operator_contract_id')
    return service


def encode_material_numeric(value, precision_digits):
    """Data-only exact-number encoding; no float conversion of mpf objectives."""
    if type(value).__module__ == 'mpmath.ctx_mp_python' and hasattr(value, '_mpf_'):
        return {'__UISR_MPF_V1__': list(value._mpf_), 'precision_digits': precision_digits}
    if isinstance(value, np.generic):
        return encode_material_numeric(value.item(), precision_digits)
    if isinstance(value, np.ndarray):
        return encode_material_numeric(value.tolist(), precision_digits)
    if type(value) in (list, tuple):
        return [encode_material_numeric(x, precision_digits) for x in value]
    if type(value) is dict:
        return {k: encode_material_numeric(x, precision_digits) for k, x in value.items()}
    if type(value) in (str, int, bool) or value is None:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise MaterialCacheError('Unsupported/nonfinite material output type')


def decode_material_numeric(value):
    """Read only validated exact mpf tokens; never pickle/eval executable data."""
    import mpmath
    contexts = {}

    def visit(item):
        if type(item) is dict and '__UISR_MPF_V1__' in item:
            if set(item) != {'__UISR_MPF_V1__', 'precision_digits'}:
                raise MaterialCacheError('Invalid numeric token keys')
            digits = item['precision_digits']; raw = item['__UISR_MPF_V1__']
            if (type(digits) is not int or digits not in (80, 110)
                    or type(raw) is not list or len(raw) != 4
                    or any(type(x) is not int for x in raw)
                    or raw[0] not in (0, 1) or raw[1] < 0 or raw[3] < 0
                    or raw[1].bit_length() != raw[3] or abs(raw[2]) > 1_000_000):
                raise MaterialCacheError('Invalid exact numeric token')
            if digits not in contexts:
                contexts[digits] = mpmath.mp.clone(); contexts[digits].dps = digits
            result = contexts[digits].mpf(tuple(raw))
            if result._mpf_ != tuple(raw):
                raise MaterialCacheError('Numeric token would lose precision')
            return result
        if type(item) is dict:
            return {k: visit(x) for k, x in item.items()}
        if type(item) is list:
            return [visit(x) for x in item]
        if item is None or type(item) in (str, int, bool):
            return item
        if type(item) is float and math.isfinite(item):
            return item
        raise MaterialCacheError('Unsupported material input data type')
    return visit(value)


class MaterialDM2:
    """The production Helmert/trace-scale DM2 definition at cached precision.

    C=H Sigma H.T; lambda_abs=lambda_rel*trace(C)/(M-1);
    score=(H(f-m)).T solve(C+lambda_abs*I, H(f-m)).
    Only the cache's already frozen zero-regularization setting is admitted.
    """
    is_material_posterior = True
    def __init__(self, resource, *, lambda_rel, reference=False):
        import mpmath
        if resource.get('scope') not in ('FULL_TRAIN_ONLY','CONDITION_TRAIN_ONLY'):
            raise MaterialCacheError('Not an authorized Full cache resource')
        self.resource = resource
        cache = resource['cache']
        self.ctx = mpmath.mp.clone()
        self.ctx.dps = cache['reference_precision'] if reference else cache['precision']
        self.lambda_rel = self.ctx.mpf(str(lambda_rel))
        metadata = cache['distance_metadata']
        if (not self.ctx.isfinite(self.lambda_rel) or self.lambda_rel != 0
                or self.ctx.mpf(str(metadata['actual_lambda'])) != 0
                or self.ctx.mpf(str(cache['actual_jitter'])) != 0
                or self.ctx.mpf(str(cache['jitter_decimal'])) != 0):
            raise MaterialCacheError('No new regularization/jitter policy is approved')
        prefix = 'reference_' if reference else ''

        def matrix(name):
            encoded = cache['_matrices'][name]
            result = self.ctx.matrix(encoded['rows'], encoded['cols'])
            if len(encoded['data']) != encoded['rows'] * encoded['cols']:
                raise MaterialCacheError('Matrix encoding length mismatch')
            for index, value in enumerate(encoded['data']):
                number = self.ctx.mpf(value)
                if number._mpf_ != value:
                    raise MaterialCacheError('Matrix load would round cached precision')
                result[index // encoded['cols'], index % encoded['cols']] = number
            return result

        self.mean = matrix(prefix+'mean')
        self.covariance = matrix(prefix+'covariance')
        self.H = matrix(prefix+'H')
        self.C = matrix(prefix+'T')
        self.factor = matrix(prefix+'L')
        self.query = cache['query']
        self.query_id = resource['query_sha256']
        self.resource_id = resource['cache_sha256']
        self.binding = {'Train_SHA256': resource['training']['Train_SHA256']}
        n = len(self.query)
        if (self.mean.rows != n or self.mean.cols != 1
                or self.covariance.rows != n or self.covariance.cols != n
                or self.H.rows != n-1 or self.H.cols != n
                or self.C.rows != n-1 or self.C.cols != n-1
                or self.factor.rows != n-1 or self.factor.cols != n-1):
            raise MaterialCacheError('Material matrix dimensions do not match Query')
        self.scale = sum(self.C[i, i] for i in range(n-1)) / (n-1)
        if self.scale <= 0:
            raise MaterialCacheError('Nonpositive contrast covariance scale')
        self.lambda_abs = self.lambda_rel*self.scale
        self.jitter = self.ctx.mpf(0)
        # O(M²) prefix sums verify all entries of H Sigma H.T, without creating
        # a new training Gram matrix or relying on the cached field name T.
        prefix_sum = self.ctx.matrix(n+1, n+1)
        for i in range(n):
            running = self.ctx.mpf(0)
            for j in range(n):
                running += self.covariance[i, j]
                prefix_sum[i+1, j+1] = prefix_sum[i, j+1] + running
        backward_tolerance = self.ctx.mpf(str(metadata['backward_error_tolerance']))
        maximum_error = self.ctx.mpf(0)
        maximum_value = max(abs(v) for v in self.C)
        for i in range(n-1):
            a, b = self.H[i, 0], self.H[i, i+1]
            if (a <= 0 or abs(b+(i+1)*a) > backward_tolerance
                    or any(self.H[i, k] != a for k in range(i+1))
                    or any(self.H[i, k] != 0 for k in range(i+2, n))
                    or abs((i+1)*a*a+b*b-1) > backward_tolerance):
                raise MaterialCacheError('Not the frozen orthogonal Helmert basis')
            for j in range(n-1):
                d, e = self.H[j, 0], self.H[j, j+1]
                row_sum = prefix_sum[i+2, j+1]-prefix_sum[i+1, j+1]
                column_sum = prefix_sum[i+1, j+2]-prefix_sum[i+1, j+1]
                reconstructed = (a*d*prefix_sum[i+1, j+1]+b*d*row_sum
                                 +a*e*column_sum+b*e*self.covariance[i+1, j+1])
                maximum_error = max(maximum_error, abs(reconstructed-self.C[i, j]))
        self.contrast_relative_error = maximum_error/maximum_value
        if self.contrast_relative_error > backward_tolerance:
            raise MaterialCacheError('Cached T is not H Sigma H.T')
        if not reference:
            effective = matrix('matrix')
            if any(effective[i, j] != self.C[i, j] for i in range(n-1) for j in range(n-1)):
                raise MaterialCacheError('Cached operator contains an unapproved perturbation')
        fresh = self.ctx.cholesky(self.C)
        difference = max(abs(fresh[i, j]-self.factor[i, j])
                         for i in range(n-1) for j in range(n-1))
        self.factor_relative_error = difference/max(abs(v) for v in fresh)
        if self.factor_relative_error > backward_tolerance:
            raise MaterialCacheError('Cached factor does not factor the contrast covariance')
        if (any(self.factor[i, i] <= 0 for i in range(n-1))
                or any(self.factor[i, j] != 0 for i in range(n-1) for j in range(i+1, n-1))):
            raise MaterialCacheError('Not a lower positive-diagonal Cholesky factor')

    def score(self, prediction):
        values = list(prediction)
        if len(values) != self.mean.rows:
            raise MaterialCacheError('Prediction/Query order-length mismatch')
        f = self.ctx.matrix([self.ctx.mpf(float(x)) if isinstance(x, np.floating)
                             else self.ctx.mpf(x) for x in values])
        if not all(self.ctx.isfinite(x) for x in f):
            raise MaterialCacheError('Nonfinite material prediction')
        residual = self.H*(f-self.mean)
        whitened = self.ctx.matrix(residual.rows, 1)
        for i in range(residual.rows):
            whitened[i] = (residual[i]-sum(self.factor[i, j]*whitened[j]
                                         for j in range(i)))/self.factor[i, i]
        # The lower Cholesky factor gives r.T C^-1 r = ||L^-1 r||².
        value = sum(x*x for x in whitened)
        if not self.ctx.isfinite(value) or value < 0:
            raise MaterialCacheError('Invalid high-precision DM2')
        return value

    def predict_candidate(self, expression):
        """Allowlisted AST evaluation at the frozen median-normalized Query.

        Integers are exact; floating literals retain their original binary64
        meaning, as specified in the cached constant_semantics. No sympification.
        """
        import ast
        tree = ast.parse(expression, mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 500:
            raise MaterialCacheError('Candidate AST safety limit')
        functions = {'sin': self.ctx.sin, 'cos': self.ctx.cos,
                     'exp': self.ctx.exp, 'log': self.ctx.log, 'sqrt': self.ctx.sqrt}
        if getattr(self, 'operator_contract_id', None) == 'MATERIAL_EIGHTOPS_V3':
            functions = {key: functions[key] for key in ('exp', 'log', 'sqrt')}

        def visit(node, x):
            if isinstance(node, ast.Expression):
                return visit(node.body, x)
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return self.ctx.mpf(node.value)
            if isinstance(node, ast.Name):
                if node.id in ('x0', 'x1'):
                    return self.ctx.mpf(float(x[int(node.id[1])]))
                if node.id in ('E', 'pi'):
                    return self.ctx.e if node.id == 'E' else self.ctx.pi
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                v = visit(node.operand, x)
                return -v if isinstance(node.op, ast.USub) else v
            if isinstance(node, ast.BinOp):
                a, b = visit(node.left, x), visit(node.right, x)
                if isinstance(node.op, ast.Add): return a+b
                if isinstance(node.op, ast.Sub): return a-b
                if isinstance(node.op, ast.Mult): return a*b
                if isinstance(node.op, ast.Div) and b != 0: return a/b
                if isinstance(node.op, ast.Pow):
                    if getattr(self, 'operator_contract_id', None) == 'MATERIAL_EIGHTOPS_V3':
                        # ** is a printer alias for products/squares/roots, not
                        # permission to generate or fit a general exponent.
                        from fractions import Fraction
                        def fixed(n):
                            if isinstance(n, ast.Constant) and type(n.value) in (int, float):
                                return Fraction(str(n.value))
                            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
                                v = fixed(n.operand)
                                return -v if isinstance(n.op, ast.USub) else v
                            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
                                denominator = fixed(n.right)
                                if denominator: return fixed(n.left)/denominator
                            raise MaterialCacheError('General Pow is excluded by the eight-operator contract')
                        exponent = fixed(node.right)
                        if exponent.denominator & (exponent.denominator-1):
                            raise MaterialCacheError('Power notation is not a square/sqrt/product alias')
                    return a**b
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in functions and len(node.args) == 1 and not node.keywords):
                a = visit(node.args[0], x)
                if node.func.id == 'log' and a <= 0:
                    raise MaterialCacheError('Candidate log domain violation')
                if node.func.id == 'sqrt' and a < 0:
                    raise MaterialCacheError('Candidate sqrt domain violation')
                return functions[node.func.id](a)
            raise MaterialCacheError('Unsupported/illegal candidate AST: '+type(node).__name__)

        values = [visit(tree, row) for row in self.query]
        if any(not isinstance(v, self.ctx.mpf) or not self.ctx.isfinite(v) for v in values):
            raise MaterialCacheError('Candidate is not finite and real on Query')
        return values

    def evaluate_candidate(self, expression):
        return self.score(self.predict_candidate(expression))

    def verify_fit_data(self, X, y):
        import torch
        if isinstance(X, torch.Tensor): X = X.detach().cpu().numpy()
        if isinstance(y, torch.Tensor): y = y.detach().cpu().numpy()
        X, y = np.asarray(X), np.asarray(y).reshape(-1)
        if X.dtype not in (np.dtype('float32'), np.dtype('float64')) or y.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise MaterialCacheError('Unexpected native material input dtype')
        training = self.resource['training']; normal = self.resource['binding']['normalization']
        expected = training['raw'] / normal['median_reference']
        if (not np.array_equal(X, expected.astype(X.dtype))
                or not np.array_equal(y, training['y'].astype(y.dtype))):
            raise MaterialCacheError('Native material input does not match the frozen Full Train/order')

    def candidate_objectives(self, expression, mse, complexity):
        """A native three-objective tuple; DM2 stays mpf for exact comparisons.

        Callers can use the existing dominates() unchanged. Persist DM2 using
        its decimal/precision or exact mpf tuple, never an implicit float cast.
        """
        if (not self.ctx.isfinite(mse) or not self.ctx.isfinite(complexity)
                or mse < 0 or complexity < 0):
            raise MaterialCacheError('Invalid native candidate objectives')
        return (mse, complexity, self.evaluate_candidate(expression))
