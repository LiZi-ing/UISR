"""Conservative, constructive coefficient-family normalization (no data input).

Only disjoint scalar arithmetic groups with proved image R or R\{0} are
absorbed. Variable denominators, nonlinear parameter maps and cross-coefficient
sharing fall back unchanged. A right inverse witnesses surjectivity; numerical
Jacobian rank is never used to choose a parameter count.
"""
import ast
import copy
import hashlib
from dataclasses import dataclass

from .safe_ast_evaluator import evaluate_ast, validate_ast
from .ast_parameterization import (ast_dump, ast_sha256, parameterize_ast_by_path,
                                  initial_parameter_values)

VERSION = 'PROVED_DISJOINT_SCALAR_COEFFICIENTS_V1'

class NotProven(ValueError):
    pass

def num(value):return ast.Constant(value=float(value))
def op(left,kind,right):return ast.BinOp(left=copy.deepcopy(left),op=kind(),right=copy.deepcopy(right))
def names(node,parameters):return {n.id for n in ast.walk(node) if isinstance(n,ast.Name) and n.id in parameters}
def features(node):return {n.id for n in ast.walk(node) if isinstance(n,ast.Name) and n.id in ('x0','x1')}
def text(node):return ast.unparse(ast.fix_missing_locations(copy.deepcopy(node)))
def value(node,bindings):return float(evaluate_ast(ast.Expression(body=copy.deepcopy(node)),bindings))

@dataclass
class Scalar:
    tree: object
    image: str
    parameters: set
    initial: float
    inverse: object
    constraints: list

def scalar(node,initial):
    used=names(node,initial)
    if features(node):raise NotProven('FEATURE_IN_SCALAR_COEFFICIENT')
    if not used:
        v=value(node,{})
        return Scalar(node,'FIXED',set(),v,lambda target:{},[])
    if isinstance(node,ast.Name) and node.id in initial:
        return Scalar(node,'R',{node.id},float(initial[node.id]),lambda target:{node.id:copy.deepcopy(target)},[])
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        child=scalar(node.operand,initial)
        return Scalar(node,child.image,child.parameters,value(node,initial),
            lambda target:child.inverse(ast.UnaryOp(op=type(node.op)(),operand=copy.deepcopy(target))),child.constraints)
    if not isinstance(node,ast.BinOp) or not isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
        raise NotProven('NONLINEAR_OR_UNSUPPORTED_SCALAR_PARAMETER_MAP: '+text(node))
    left,right=scalar(node.left,initial),scalar(node.right,initial)
    if left.parameters & right.parameters:raise NotProven('SHARED_PARAMETER_WITHIN_COEFFICIENT')
    constraints=left.constraints+right.constraints
    if isinstance(node.op,ast.Div):constraints=constraints+[dict(kind='NONZERO_ORIGINAL_PARAMETER_EXPRESSION',expression=text(node.right))]
    def anchor(child,nonzero=False):
        if child.image=='FIXED':
            if nonzero and child.initial==0:raise NotProven('ZERO_FIXED_DENOMINATOR_OR_MULTIPLIER')
            return copy.deepcopy(child.tree),{}
        desired=child.initial
        if nonzero and desired==0:desired=1.
        assignment=child.inverse(num(desired))
        return num(desired),{k:copy.deepcopy(v) for k,v in assignment.items()}
    def combine(child,target,other):
        answer=child.inverse(target)
        if set(answer)&set(other):raise NotProven('INVERSE_PARAMETER_OVERLAP')
        return {**answer,**copy.deepcopy(other)}
    if isinstance(node.op,(ast.Add,ast.Sub)):
        if left.image=='R':
            a,assign=anchor(right)
            fn=lambda target:combine(left,op(target,ast.Sub if isinstance(node.op,ast.Add) else ast.Add,a),assign)
            image='R'
        elif right.image=='R':
            a,assign=anchor(left)
            fn=lambda target:combine(right,op(target,ast.Sub,a) if isinstance(node.op,ast.Add) else op(a,ast.Sub,target),assign)
            image='R'
        else:raise NotProven('SHIFTED_OR_COMBINED_PUNCTURED_COEFFICIENT_RANGE_NOT_PROVED')
    elif isinstance(node.op,ast.Mult):
        if left.image=='R' or right.image=='FIXED':chosen,other=left,right
        else:chosen,other=right,left
        if chosen.image not in ('R','NZ'):raise NotProven('UNPROVED_PRODUCT_IMAGE')
        a,assign=anchor(other,True)
        fn=lambda target:combine(chosen,op(target,ast.Div,a),assign)
        image=chosen.image
    else:
        if left.image in ('R','NZ'):
            a,assign=anchor(right,True)
            fn=lambda target:combine(left,op(target,ast.Mult,a),assign)
            image=left.image
        elif left.image=='FIXED' and left.initial!=0 and right.image in ('R','NZ'):
            fn=lambda target:combine(right,op(left.tree,ast.Div,target),{})
            image='NZ'
        else:raise NotProven('DEGENERATE_OR_UNPROVED_RATIO_IMAGE')
    return Scalar(node,image,left.parameters|right.parameters,value(node,initial),fn,constraints)

def _basis_product(left,right):
    if isinstance(left,ast.Constant) and left.value==1:return copy.deepcopy(right)
    if isinstance(right,ast.Constant) and right.value==1:return copy.deepcopy(left)
    factors=[]
    def collect(n):
        if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Mult):collect(n.left);collect(n.right)
        else:factors.append(copy.deepcopy(n))
    collect(left);collect(right);factors.sort(key=ast_dump)
    result=factors[0]
    for f in factors[1:]:result=op(result,ast.Mult,f)
    return result

def decompose(node,initial):
    if not features(node):return [(num(1),node)]
    if not names(node,initial):return [(node,num(1))]
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        return [(b,ast.UnaryOp(op=type(node.op)(),operand=copy.deepcopy(c))) for b,c in decompose(node.operand,initial)]
    if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub)):
        right=decompose(node.right,initial)
        if isinstance(node.op,ast.Sub):right=[(b,ast.UnaryOp(op=ast.USub(),operand=c)) for b,c in right]
        return decompose(node.left,initial)+right
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mult):
        pairs=[(_basis_product(a,b),op(c,ast.Mult,d)) for a,c in decompose(node.left,initial) for b,d in decompose(node.right,initial)]
        if len(pairs)>128:raise NotProven('EXPANSION_SAFETY_LIMIT')
        return pairs
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Div):
        if features(node.right):raise NotProven('VARIABLE_DENOMINATOR_DOMAIN_NOT_NORMALIZED')
        return [(b,op(c,ast.Div,node.right)) for b,c in decompose(node.left,initial)]
    raise NotProven('PARAMETER_INSIDE_NONLINEAR_FEATURE_OR_POWER')

def normalize(candidate,registry):
    original=ast.parse(candidate['original_expression'],mode='eval')
    parameterized=parameterize_ast_by_path(original,registry)
    initial=initial_parameter_values(registry)
    meta=dict(version=VERSION,original_candidate_id=candidate['candidate_id'],original_ast=ast_dump(original),
              original_parameterized_ast=ast_dump(parameterized),canonical_ast=None,
              original_parameter_count=len(initial),canonical_parameter_count=len(initial),
              parameter_mapping=[],domain_constraints=[],normalization_status='FALLBACK_UNCHANGED',rejection_reason=None,applied=False)
    try:
        if len(list(ast.walk(parameterized)))>2000:raise NotProven('AST_SAFETY_LIMIT')
        if not initial:raise NotProven('NO_FREE_PARAMETERS')
        grouped={}
        for basis,coefficient in decompose(parameterized.body,initial):
            key=ast_dump(basis)
            if key in grouped:grouped[key]=(basis,op(grouped[key][1],ast.Add,coefficient))
            else:grouped[key]=(basis,coefficient)
        proven=[];seen=set()
        for key,(basis,coefficient) in sorted(grouped.items()):
            proof=scalar(coefficient,initial)
            if proof.parameters & seen:raise NotProven('PARAMETERS_COUPLE_DIFFERENT_BASIS_COEFFICIENTS')
            seen|=proof.parameters;proven.append((basis,proof))
        if seen!=set(initial):raise NotProven('PARAMETERS_LOST_IN_DECOMPOSITION')
        count=sum(bool(p.parameters) for _,p in proven)
        if not count or count>len(initial):raise NotProven('DEGENERATE_OR_EXPANDED_PARAMETER_COUNT')
        parts=[];bindings={};nonzero=[];maps=[]
        for i,(basis,proof) in enumerate(proven):
            if not proof.parameters:parts.append(op(proof.tree,ast.Mult,basis));continue
            symbol='theta_'+str(100001+i);coefficient=ast.Name(id=symbol,ctx=ast.Load());bindings[symbol]=proof.initial
            if proof.image=='NZ':nonzero.append(symbol)
            inverse=proof.inverse(coefficient)
            if set(inverse)!=proof.parameters:raise NotProven('INCOMPLETE_RIGHT_INVERSE')
            maps.append(dict(canonical_symbol=symbol,parameter_id=candidate['candidate_id']+'::canonical_coefficient::'+hashlib.sha256(ast_dump(basis).encode()).hexdigest(),basis_ast=ast_dump(basis),basis_expression=text(basis),forward_original_parameter_expression=text(proof.tree),original_parameter_namespace='original Scheme A theta symbols',canonical_parameter_namespace='theta_100001 and above',original_symbols=sorted(proof.parameters),initial_value=proof.initial,image='R' if proof.image=='R' else 'R_EXCLUDING_ZERO',right_inverse={k:text(v) for k,v in inverse.items()},proof='Disjoint scalar arithmetic groups; constructive right inverse covers the entire specified coefficient range',domain_constraints=proof.constraints))
            parts.append(coefficient if isinstance(basis,ast.Constant) and basis.value==1 else op(coefficient,ast.Mult,basis))
        body=parts[0]
        for part in parts[1:]:body=op(body,ast.Add,part)
        tree=ast.fix_missing_locations(ast.Expression(body=body));validate_ast(tree)
        meta.update(canonical_ast=ast_dump(tree),canonical_expression=ast.unparse(tree),canonical_parameter_count=count,parameter_mapping=maps,domain_constraints=[c for m in maps for c in m['domain_constraints']],normalization_status='PROVED_NO_COUNT_REDUCTION' if count==len(initial) else 'PROVED_EQUIVALENT_FAMILY',applied=count<len(initial))
        if not meta['applied']:return meta,parameterized,registry,initial,[]
        rows=[]
        def walk(n,path):
            if isinstance(n,ast.Name) and n.id in bindings:
                entry=next(m for m in maps if m['canonical_symbol']==n.id)
                rows.append(dict(symbol=n.id,node_path=path,parameter_id=entry['parameter_id'],initial_value=bindings[n.id],parameter_role='PROPOSED_FREE',sharing_status='INDEPENDENT_PROVED_COEFFICIENT'))
            for field,v in ast.iter_fields(n):
                if isinstance(v,ast.AST):walk(v,path+'.'+field)
                elif isinstance(v,list):
                    for j,c in enumerate(v):
                        if isinstance(c,ast.AST):walk(c,path+'.'+field+'['+str(j)+']')
        walk(tree,'root')
        if len(rows)!=count:raise NotProven('CANONICAL_SYMBOL_OCCURRENCE_MISMATCH')
        canonical_registry=dict(candidate_id=candidate['candidate_id'],parameters=rows,p_proposed=count,p_approved=None,parameterization_status='PROVED_CANONICAL_COEFFICIENTS',parameterization_id=ast_sha256(tree),fixed_basis_ast=[ast_dump(b) for b,_ in proven],original_registry_retained=True)
        return meta,tree,canonical_registry,bindings,nonzero
    except (ValueError,OverflowError,TypeError) as error:
        meta.update(normalization_status='FALLBACK_UNCHANGED',rejection_reason=str(error),applied=False)
        return meta,parameterized,registry,initial,[]
