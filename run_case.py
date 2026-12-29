"""Run a named input or a paired revision. Output is JSON."""
import argparse
import json
from pathlib import Path
from als import ALS, CoverageLoss, load_case, load_revision

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',nargs='?',default='tless_15_00_natural')
    p.add_argument('--revision', action='store_true',help='Use a name from data/revisions.json')
    p.add_argument('--nodes',type=int,default=2047)
    p.add_argument('--bits',type=int,choices=[16,32],default=16)
    p.add_argument('--lines',type=int,default=16384)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--directory',type=Path,default=Path(__file__).parent/'data')
    a=p.parse_args()
    if a.revision:
        x,g,settings=load_revision(a.name,a.directory)
        m=CoverageLoss(x,g,nodes=a.nodes,**settings)
        lo,hi=m.bounds()
        result=dict(lost_fraction_bounds=[float(lo),float(hi)],exact_fractions=[str(lo),str(hi)])
    else:
        x,settings=load_case(a.name,a.directory)
        m=ALS(x,nodes=a.nodes,bits=a.bits,**settings)
        result=dict(uncovered_fraction=m.estimate(a.lines,a.seed),bounds=m.bounds(),
                    fixed_map=m.spatial_error(),example_gap_boxes=m.witnesses()[:2])
    print(json.dumps(dict(name=a.name,**result),indent=2,allow_nan=False))

if __name__=='__main__':main()
