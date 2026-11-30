"""Candidate-only exact scalar-island quotient; no data or truth inputs.

Unlike V1's disjoint expanded coefficients, this preserves coupling by keeping
feature-containing sums/products intact. Only independent feature-free groups
with a proved image AND constructive right inverse are reduced. Variable
denominators are never cancelled. Unsupported images remain unchanged.
"""
import ast, copy, hashlib, math
from dataclasses import dataclass
from .canonical_parameterization import normalize as normalize_v1
from .ast_parameterization import (ast_dump, ast_sha256, parameterize_ast_by_path,
                                  initial_parameter_values)
from .safe_ast_evaluator import evaluate_ast, validate_ast

VERSION='SCALAR_IMAGE_RIGHT_INVERSE_CANDIDATE_V1'
class Unproved(ValueError):pass
def text(n):return ast.unparse(ast.fix_missing_locations(copy.deepcopy(n)))
def binary(a,op,b):return ast.BinOp(left=a,op=op(),right=b)
def features(n):return {x.id for x in ast.walk(n) if isinstance(x,ast.Name) and x.id in ('x0','x1')}
def parameters(n,initial):return {x.id for x in ast.walk(n) if isinstance(x,ast.Name) and x.id in initial}

@dataclass
class Image:
    kind:str
    used:set
    initial:float
    lift:object
    recipe:object

def merge(a,b):
    if set(a)&set(b):raise Unproved('SHARED_SCALAR_PARAMETERS')
    return {**a,**b}
def anchor(p):return p.initial if p.kind=='FIXED' else {'R':1.,'NZ':1.,'POS':1.,'NEG':-1.,'UNIT':1.}[p.kind]
def neg(p):
    return Image({'POS':'NEG','NEG':'POS'}.get(p.kind,p.kind),p.used,-p.initial,lambda t:p.lift(-t),{'negate':p.recipe})

def product(a,b):
    if a.used&b.used:raise Unproved('SHARED_SCALAR_PARAMETERS')
    if not a.used and not b.used:return Image('FIXED',set(),a.initial*b.initial,lambda t:{},{'fixed':a.initial*b.initial})
    if a.kind=='FIXED':a,b=b,a
    if b.kind=='FIXED':
        v=b.initial
        if not v:raise Unproved('ZERO_FIXED_MULTIPLIER_WITH_DOMAIN_PARAMETERS')
        kind=a.kind
        if kind=='UNIT' and abs(v)!=1:raise Unproved('BOUNDED_SCALED_IMAGE_NOT_IMPLEMENTED')
        if v<0:kind={'POS':'NEG','NEG':'POS'}.get(kind,kind)
        return Image(kind,a.used,a.initial*v,lambda t:a.lift(t/v),{'scale':v,'child':a.recipe})
    if a.kind=='UNIT' and b.kind!='UNIT':a,b=b,a
    if a.kind=='R':
        v=anchor(b)
        return Image('R',a.used|b.used,a.initial*b.initial,lambda t:merge(a.lift(t/v),b.lift(v)),{'product_R_anchor':v,'children':[a.recipe,b.recipe]})
    if b.kind=='R':return product(b,a)
    if b.kind=='UNIT' and a.kind in ('POS','NEG','NZ'):
        def lift(t):
            size=max(1.,abs(t));v=-size if a.kind=='NEG' else size
            return merge(a.lift(v),b.lift(t/v))
        return Image('R',a.used|b.used,a.initial*b.initial,lift,{'unbounded_times_unit':'A=sign*max(1,abs(t)); B=t/A','children':[a.recipe,b.recipe]})
    if a.kind==b.kind=='UNIT':
        return Image('UNIT',a.used|b.used,a.initial*b.initial,lambda t:merge(a.lift(t),b.lift(1.)),{'unit_product_anchor_one':[a.recipe,b.recipe]})
    if a.kind in ('POS','NEG','NZ') and b.kind in ('POS','NEG','NZ'):
        kind='NZ' if 'NZ' in (a.kind,b.kind) else ('POS' if a.kind==b.kind else 'NEG')
        v=anchor(b)
        return Image(kind,a.used|b.used,a.initial*b.initial,lambda t:merge(a.lift(t/v),b.lift(v)),{'nonzero_product_anchor':v,'children':[a.recipe,b.recipe]})
    raise Unproved('PRODUCT_IMAGE_NOT_PROVED')

def prove_scalar(node,initial):
    if features(node):raise Unproved('FEATURE_IN_SCALAR_ISLAND')
    used=parameters(node,initial);v=float(evaluate_ast(ast.Expression(body=node),initial))
    if not math.isfinite(v):raise Unproved('NONFINITE_OR_ILLEGAL_SOURCE_INITIAL')
    if not used:return Image('FIXED',set(),v,lambda target:{},{'fixed':text(node)})
    if isinstance(node,ast.Name):return Image('R',used,v,lambda target:{node.id:target},{'free_real':node.id})
    if isinstance(node,ast.UnaryOp):
        p=prove_scalar(node.operand,initial)
        return neg(p) if isinstance(node.op,ast.USub) else p
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and len(node.args)==1:
        p=prove_scalar(node.args[0],initial);name=node.func.id
        if name=='exp' and p.kind=='R':return Image('POS',used,v,lambda t:p.lift(math.log(t)),{'exp_R_to_POS':p.recipe})
        if name=='log' and p.kind in ('R','NZ','POS'):return Image('R',used,v,lambda t:p.lift(math.exp(t)),{'log_positive_domain_to_R':p.recipe})
        if name in ('sin','cos') and p.kind in ('R','NZ','POS'):
            def lift(t):
                z=math.asin(t) if name=='sin' else math.acos(t)
                if p.kind!='R':z+=2*math.pi
                return p.lift(z)
            return Image('UNIT',used,v,lift,{'trigonometric_full_unit_image':name,'positive_preimage_shift':'2*pi','child':p.recipe})
        raise Unproved('NONLINEAR_IMAGE_NOT_PROVED: '+text(node))
    if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
        a=prove_scalar(node.left,initial);b=prove_scalar(node.right,initial)
        if a.used&b.used:raise Unproved('SHARED_SCALAR_PARAMETERS')
        if isinstance(node.op,ast.Sub):b=neg(b)
        if isinstance(node.op,(ast.Add,ast.Sub)):
            if a.kind!='R' and b.kind=='R':a,b=b,a
            if a.kind=='R':
                k=anchor(b)
                return Image('R',used,v,lambda t:merge(a.lift(t-k),b.lift(k)),{'real_plus_independent_anchor':k,'children':[a.recipe,b.recipe]})
            if a.kind==b.kind and a.kind in ('POS','NEG'):
                return Image(a.kind,used,v,lambda t:merge(a.lift(t/2),b.lift(t/2)),{'same_sign_sum_split_half':[a.recipe,b.recipe]})
            if {a.kind,b.kind}=={'POS','NEG'}:
                if a.kind=='NEG':a,b=b,a
                def lift(t):
                    k=max(t,0.)+1
                    return merge(a.lift(k),b.lift(t-k))
                return Image('R',used,v,lift,{'positive_plus_negative':'a=max(t,0)+1; b=t-a','children':[a.recipe,b.recipe]})
            if a.kind=='FIXED' and a.initial==0:return b
            if b.kind=='FIXED' and b.initial==0:return a
            raise Unproved('SUM_IMAGE_NOT_PROVED')
        if isinstance(node.op,ast.Mult):return product(a,b)
        if b.kind=='FIXED':
            if b.initial==0:raise Unproved('ZERO_SOURCE_DENOMINATOR')
            return product(a,Image('FIXED',set(),1/b.initial,lambda t:{},{'fixed_reciprocal':b.recipe}))
        if b.kind in ('R','NZ','POS','NEG'):
            reciprocal=Image('NZ' if b.kind=='R' else b.kind,b.used,1/b.initial,lambda t:b.lift(1/t),{'reciprocal_nonzero_domain':b.recipe})
            return product(a,reciprocal)
        if b.kind=='UNIT' and a.kind=='R':
            return Image('R',used,v,lambda t:merge(a.lift(t),b.lift(1.)),{'real_over_nonzero_unit_anchor_one':[a.recipe,b.recipe]})
        raise Unproved('RATIO_IMAGE_NOT_PROVED')
    raise Unproved('SCALAR_AST_NOT_PROVED: '+text(node))

def normalize(candidate,registry):
    # Keep all V1 proven transformations exactly; only expand failed coverage.
    prior=normalize_v1(candidate,registry)
    if prior[0]['applied']:return prior
    original=ast.parse(candidate['original_expression'],mode='eval');tree=parameterize_ast_by_path(original,registry);initial=initial_parameter_values(registry)
    proofs=[];bindings={};nonzero=[];proof_objects=[]
    def collapse(n):
        p=prove_scalar(n,initial)
        if len(p.used)<2:return n
        symbol='theta_'+str(200001+len(proofs));leaf=ast.Name(id=symbol,ctx=ast.Load())
        if p.kind in ('R','NZ'):replacement=leaf;value=p.initial
        elif p.kind in ('POS','NEG'):
            replacement=ast.Call(func=ast.Name(id='exp',ctx=ast.Load()),args=[leaf],keywords=[])
            if p.kind=='NEG':replacement=ast.UnaryOp(op=ast.USub(),operand=replacement)
            value=math.log(abs(p.initial))
        elif p.kind=='UNIT':replacement=ast.Call(func=ast.Name(id='sin',ctx=ast.Load()),args=[leaf],keywords=[]);value=math.asin(p.initial)
        else:raise Unproved('UNREPRESENTED_IMAGE')
        if p.kind=='NZ':nonzero.append(symbol)
        bindings[symbol]=value;proof_objects.append((symbol,p))
        proofs.append(dict(canonical_symbol=symbol,original_symbols=sorted(p.used),original_scalar_expression=text(n),image=p.kind,canonical_scalar_expression=text(replacement),source_initial=p.initial,latent_initial=value,right_inverse_recipe=p.recipe,proof='Exact image plus constructive right inverse; independent scalar island, feature skeleton not expanded or cancelled'))
        return replacement
    def rewrite(n):
        if not features(n):
            try:return collapse(n)
            except (Unproved,ValueError,OverflowError,ZeroDivisionError):pass
        if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Mult,ast.Div)) and features(n):
            scalars=[];bases=[]
            def collect(v):
                if not features(v):scalars.append(v)
                elif isinstance(v,ast.BinOp) and isinstance(v.op,ast.Mult):collect(v.left);collect(v.right)
                elif isinstance(v,ast.BinOp) and isinstance(v.op,ast.Div) and not features(v.right):collect(v.left);scalars.append(binary(ast.Constant(value=1),ast.Div,v.right))
                else:bases.append(v)
            collect(n)
            if scalars:
                scalar=copy.deepcopy(scalars[0])
                for v in scalars[1:]:scalar=binary(scalar,ast.Mult,copy.deepcopy(v))
                try:reduced=collapse(scalar)
                except (Unproved,ValueError,OverflowError,ZeroDivisionError):reduced=None
                if reduced is not None and text(reduced)!=text(scalar):
                    values=[rewrite(v) for v in bases]+[reduced];result=values[0]
                    for v in values[1:]:result=binary(result,ast.Mult,v)
                    return result
        if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Sub)) and features(n):
            scalars=[];bases=[]
            def collect(v,sign=1):
                if isinstance(v,ast.BinOp) and isinstance(v.op,(ast.Add,ast.Sub)):
                    collect(v.left,sign);collect(v.right,sign*(-1 if isinstance(v.op,ast.Sub) else 1))
                else:(bases if features(v) else scalars).append(v if sign==1 else ast.UnaryOp(op=ast.USub(),operand=v))
            collect(n)
            if len(scalars)>1:
                scalar=copy.deepcopy(scalars[0])
                for v in scalars[1:]:scalar=binary(scalar,ast.Add,copy.deepcopy(v))
                try:reduced=collapse(scalar)
                except (Unproved,ValueError,OverflowError,ZeroDivisionError):reduced=None
                if reduced is not None and text(reduced)!=text(scalar):
                    values=[rewrite(v) for v in bases]+[reduced];result=values[0]
                    for v in values[1:]:result=binary(result,ast.Add,v)
                    return result
        result=copy.copy(n)
        for field,v in ast.iter_fields(n):
            if isinstance(v,ast.AST):setattr(result,field,rewrite(v))
            elif isinstance(v,list):setattr(result,field,[rewrite(a) if isinstance(a,ast.AST) else a for a in v])
        return result
    try:
        body=rewrite(tree.body);new=ast.fix_missing_locations(ast.Expression(body=body));validate_ast(new)
        used={n.id for n in ast.walk(new) if isinstance(n,ast.Name)}
        values={**{k:v for k,v in initial.items() if k in used},**bindings}
        if len(values)>=len(initial):return prior
        rows=[]
        def walk(n,path):
            if isinstance(n,ast.Name) and n.id in values:rows.append(dict(symbol=n.id,node_path=path,parameter_id=candidate['candidate_id']+'::scalar_family::'+n.id,initial_value=values[n.id],parameter_role='PROPOSED_FREE',sharing_status='PRESERVED_FEATURE_COUPLING'))
            for field,v in ast.iter_fields(n):
                if isinstance(v,ast.AST):walk(v,path+'.'+field)
                elif isinstance(v,list):
                    for j,c in enumerate(v):
                        if isinstance(c,ast.AST):walk(c,path+'.'+field+'['+str(j)+']')
        walk(new,'root')
        if len(rows)!=len(values):raise Unproved('REPEATED_CANONICAL_SYMBOL')
        reg=dict(candidate_id=candidate['candidate_id'],parameters=rows,p_proposed=len(values),p_approved=None,parameterization_status='PROVED_SCALAR_ISLAND_IMAGES',parameterization_id=ast_sha256(new),original_registry_retained=True)
        meta=dict(version=VERSION,applied=True,normalization_status='PROVED_EQUIVALENT_SCALAR_ISLAND_FAMILY',original_candidate_id=candidate['candidate_id'],original_ast=ast_dump(original),canonical_ast=ast_dump(new),canonical_expression=text(new),original_parameter_count=len(initial),canonical_parameter_count=len(values),parameter_mapping=proofs,domain_constraints='All original feature-domain restrictions preserved. Scalar parameter-domain restrictions are represented by image maps and constructive lifts; no variable-denominator cancellation.',rejection_reason=None)
        return meta,new,reg,values,nonzero
    except (Unproved,ValueError,OverflowError,ZeroDivisionError):return prior
