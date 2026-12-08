"""Optional analysis from the separately hosted cell metadata; default figure builds do not run this."""
from pathlib import Path
import argparse,os,sys,tempfile
REPO=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('analysis',choices=['brain','external','survey','axis','shared','abca2','robustness','tma'])
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,default=REPO/'results/recomputed')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--sample',help='Analyze only this survey sample.')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    os.environ['RANKEDMI_DATA_DIR']=str(a.data_dir.resolve());os.environ['RANKEDMI_OUTPUT_DIR']=str(a.output.resolve())
    os.environ.setdefault('NUMBA_CACHE_DIR',str(Path(tempfile.gettempdir())/'rankedmi-numba'))
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
    if a.analysis=='brain':
        from analysis.brain import compute
        compute(a.workers)
        from analysis.evaluate import evaluate_repeat,summarize,full_distances
        from concurrent.futures import ProcessPoolExecutor,as_completed
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(evaluate_repeat,i) for i in range(5)]
            for f in as_completed(futures):print(f.result(),flush=True)
        summarize();full_distances()
    elif a.analysis=='external':
        from analysis.external import main as run
        run()
    elif a.analysis=='survey':
        from analysis.survey import compute
        compute(a.data_dir,a.output,a.sample)
    elif a.analysis=='shared':
        from analysis.shared import compute
        compute(a.workers)
    elif a.analysis=='abca2':
        from analysis.generalization import abca2
        abca2(a.data_dir,a.output,REPO/'data/derived')
    elif a.analysis=='robustness':
        from analysis.robustness import compute
        compute(a.data_dir,a.output,REPO/'data/derived',a.workers)
    elif a.analysis=='tma':
        from analysis.tma import compute
        compute(a.data_dir,a.output,a.workers)
    else:
        from analysis.regional import compute
        compute(a.data_dir,a.output)

if __name__=='__main__':main()
