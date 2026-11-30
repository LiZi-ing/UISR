"""Recursive numeric AST interpretation; never compiles or executes Python code."""
import ast
import math
import re

import numpy as np


class UnsupportedASTError(ValueError):
    status = 'UNKNOWN'


class ASTEvaluationError(ValueError):
    pass


FUNCTIONS = {'sin': np.sin, 'cos': np.cos, 'exp': np.exp, 'log': np.log, 'sqrt': np.sqrt}
CONSTANTS = {'E': math.e, 'pi': math.pi}
BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
          ast.Div: np.true_divide, ast.Pow: np.power}
UNARY = {ast.UAdd: np.positive, ast.USub: np.negative}
THETA = re.compile(r'theta_[1-9][0-9]*\Z')
NUMPY_SCALARS = {np.dtype(name).type for name in (
    'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64',
    'float16', 'float32', 'float64', 'longdouble')}


def validate_ast(tree, *, allow_theta=True):
    """Validate every branch before evaluation, including names and call arity."""
    def visit(node):
        if isinstance(node, ast.Expression):
            visit(node.body)
        elif isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise UnsupportedASTError('Only real numeric Constant nodes are allowed')
            try:
                finite = math.isfinite(float(node.value))
            except (OverflowError, ValueError):
                finite = False
            if not finite:
                raise UnsupportedASTError('Constant is outside finite float64 range')
        elif isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load) or not (
                    node.id in ('x0', 'x1', 'E', 'pi') or allow_theta and THETA.fullmatch(node.id)):
                raise UnsupportedASTError('Unsupported name: ' + node.id)
        elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            visit(node.left)
            visit(node.right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            visit(node.operand)
        elif isinstance(node, ast.Call):
            if (not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS
                    or not isinstance(node.func.ctx, ast.Load)
                    or len(node.args) != 1 or node.keywords):
                raise UnsupportedASTError('Only allowlisted unary functions with one positional argument are allowed')
            visit(node.args[0])
        else:
            raise UnsupportedASTError('Unsupported AST node: ' + type(node).__name__)
    visit(tree)
    return tree


def _numeric(value):
    # Do not invoke arbitrary objects' __array__ or ndarray-subclass methods.
    if type(value) not in (int, float, np.ndarray) and type(value) not in NUMPY_SCALARS:
        raise ASTEvaluationError('Only plain real scalars or NumPy arrays are accepted')
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf':
        raise ASTEvaluationError('Inputs must be real numeric scalars or arrays')
    try:
        array = array.astype(np.float64, copy=False)
    except (OverflowError, ValueError, TypeError) as error:
        raise ASTEvaluationError('Input cannot be represented in float64') from error
    if not np.all(np.isfinite(array)):
        raise ASTEvaluationError('Nonfinite input')
    return array


def evaluate_ast(tree, bindings=None):
    """Interpret a validated AST using NumPy operations and explicit bindings.

    Division by zero, domain failures, overflow and nonfinite outputs are errors.
    Underflow may round to finite zero; it is not silently used to replace errors.
    """
    validate_ast(tree)
    if bindings is not None and type(bindings) is not dict:
        raise ASTEvaluationError('Bindings must be a plain dictionary')
    bindings = {} if bindings is None else dict(bindings)
    for name in bindings:
        if not isinstance(name, str) or name in CONSTANTS or not (name in ('x0', 'x1') or THETA.fullmatch(name)):
            raise ASTEvaluationError('Invalid or reserved input binding: ' + str(name))
    context = {name: _numeric(value) for name, value in bindings.items()}

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant):
            return np.asarray(float(node.value), dtype=np.float64)
        if isinstance(node, ast.Name):
            if node.id in CONSTANTS:
                return np.asarray(CONSTANTS[node.id], dtype=np.float64)
            if node.id not in context:
                raise ASTEvaluationError('Missing binding: ' + node.id)
            return context[node.id]
        if isinstance(node, ast.BinOp):
            return BINARY[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp):
            return UNARY[type(node.op)](visit(node.operand))
        if isinstance(node, ast.Call):
            return FUNCTIONS[node.func.id](visit(node.args[0]))
        raise UnsupportedASTError(type(node).__name__)

    try:
        with np.errstate(divide='raise', invalid='raise', over='raise', under='ignore'):
            result = np.asarray(visit(tree), dtype=np.float64)
    except (FloatingPointError, OverflowError, ZeroDivisionError, ValueError) as error:
        raise ASTEvaluationError('Invalid numeric AST evaluation: ' + str(error)) from error
    if not np.all(np.isfinite(result)):
        raise ASTEvaluationError('Nonfinite result')
    return result.item() if result.ndim == 0 else result
