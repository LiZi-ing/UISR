"""Deterministic Section4.1 data artifacts; never trains GP or runs search."""
from pathlib import Path
import csv,hashlib,json
import numpy as np

VERSION='UISR_SYNTHETIC_GENERATOR_1'
ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'experiments/section_4_1'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def truth(name,X):
    if name=='F1_LINEAR':return .20+.05*X[:,0]+.10*X[:,1]
    if name=='F2_INTERACTION':return .20+.08*X[:,0]*X[:,1]
    raise ValueError('Unknown truth')
def inputs(spec,count):
    p=(ROOT/spec['path']).resolve()
    if not p.is_relative_to(ROOT) or sha(p)!=spec['sha256']:raise ValueError('Input identity')
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['row','x0','x1']:raise ValueError('Input columns')
        rows=list(reader)
    if len(rows)!=count or [int(r['row']) for r in rows]!=list(range(count)):raise ValueError('Input row identity')
    x=np.asarray([[float(r['x0']),float(r['x1'])] for r in rows],dtype=np.float64)
    if not np.all(np.isfinite(x)):raise ValueError('Nonfinite input')
    return x
def generate(config,output):
    allowed={'schema_version','generator_version','scope','approved','input_design','data_seed','search_seeds','sigmas','replicates','noise_pairing'}
    if set(config)!=allowed or config['schema_version']!=1 or config['generator_version']!=VERSION:raise ValueError('Unknown configuration/schema')
    if config['scope'] not in ['INTERFACE_TEST','FORMAL_DATA']:raise ValueError('Scope')
    if not config['approved'] and config['scope']!='INTERFACE_TEST':raise ValueError('Formal generation requires explicit approval')
    if type(config['data_seed'])!=int or config['data_seed']<0:raise ValueError('Explicit data_seed required')
    if config['search_seeds']!=[7,27,47,57,67,77] or config['sigmas']!=[.002,.005,.010] or config['replicates']!=['R01','R02','R03']:raise ValueError('Frozen matrix dimensions')
    if config['noise_pairing']!='SHARED_STANDARD_NORMAL_BY_REPLICATE_ACROSS_TRUTH_AND_SIGMA':raise ValueError('Noise pairing contract')
    x=inputs(config['input_design']['Train'],30);q=inputs(config['input_design']['Test'],50)
    if set(map(tuple,x))&set(map(tuple,q)):raise ValueError('Exact Train/Test input overlap')
    out=Path(output).resolve()
    if not out.is_relative_to(WORK.resolve()):raise ValueError('Output outside Section4.1')
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    def write(name,columns,data):
        p=out/name
        with p.open('x',encoding='utf8',newline='') as f:
            writer=csv.writer(f,lineterminator='\n');writer.writerow(columns)
            for row in data:writer.writerow([format(float(v),'.17g') for v in row])
        records.append(dict(path=name,sha256=sha(p),rows=len(data),columns=columns))
    states=[];z=[]
    for rep,child in zip(config['replicates'],np.random.SeedSequence(config['data_seed']).spawn(3)):
        rng=np.random.Generator(np.random.PCG64(child));before=rng.bit_generator.state
        noise=rng.standard_normal(30);z.append(noise)
        states.append(dict(replicate=rep,spawn_key=list(child.spawn_key),before=before,after=rng.bit_generator.state))
    for name in ['F1_LINEAR','F2_INTERACTION']:
        clean=truth(name,x)
        write(name+'_TRAIN_TRUTH.csv',['x0','x1','y_true'],np.column_stack([x,clean]))
        write(name+'_TEST50.csv',['x0','x1','y'],np.column_stack([q,truth(name,q)]))
        for sigma,label in zip(config['sigmas'],['S002','S005','S010']):
            for rep,noise in zip(config['replicates'],z):
                prefix=name+'_'+label+'_'+rep
                write(prefix+'_TRAIN.csv',['x0','x1','y','u'],np.column_stack([x,clean+sigma*noise,np.full(30,sigma)]))
                write(prefix+'_NOISE.csv',['row','y_true','standard_normal','observation_noise'],np.column_stack([np.arange(30),clean,noise,sigma*noise]))
    manifest=dict(generator_version=VERSION,generator_source_sha256=sha(__file__),config=config,configuration_sha256=canonical(config),numpy_version=np.__version__,source='DERIVED_FROM_APPROVED_TRUTH_V1',scope=config['scope'],approval=config['approved'],data_seed=config['data_seed'],search_seeds_not_used_for_generation=config['search_seeds'],input_sha={k:v['sha256'] for k,v in config['input_design'].items()},RNG_states=states,outputs=records,Test_noise=False,normalization='None: original raw fixed input coordinates')
    with (out/'GENERATION_MANIFEST.json').open('x',encoding='utf8') as f:json.dump(manifest,f,indent=2,allow_nan=False)
    return manifest

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();c=Path(args.config)
    if not c.is_absolute():c=ROOT/c
    output=Path(args.output)
    if not output.is_absolute():output=WORK/'results'/output
    generate(json.loads(c.read_text(encoding='utf8')),output)
