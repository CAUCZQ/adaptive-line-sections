"""Check the input arrays, frozen panels and revision membership. No downloads."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from als.datasets import _pool, _DEFAULT, load_case, load_revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=_DEFAULT)
    parser.add_argument('--require-shift',action='store_true')
    args = parser.parse_args()
    specs = json.loads((_DEFAULT / "manifest.json").read_text())
    tasks = json.loads((_DEFAULT / "tasks.json").read_text())
    edits = json.loads((_DEFAULT / "revisions.json").read_text())
    assert len({t["name"] for t in tasks}) == len(tasks) == 64
    assert len({t["name"] for t in edits}) == len(edits) == 384
    assert Counter(t["dataset"] for t in edits)=={d:96 for d in specs}
    assert Counter((t["dataset"], t["layout"]=="natural") for t in tasks)=={(d,v):8 for d in specs for v in (False, True)}
    for ds in specs:
        n,d = specs[ds]['shape']
        jobs = [t for t in tasks if t['dataset']==ds]
        pairs = [t for t in edits if t['dataset']==ds]
        for t in jobs+pairs:
            for key in ('rows', 'base_rows'):
                if key not in t: continue
                ids=t[key]
                assert min(ids)>=0 and max(ids)<n and len(set(ids))==len(ids)
        if ds=='shift' and not (args.directory/'shift.npz').exists() and not args.require_shift:
            print('SHIFT indices checked. Local coordinates absent. See data/README.md.')
            continue
        x = _pool(args.directory,ds)
        assert np.all((x>=0)&(x<=1))
        for t in jobs:
            a,cfg=load_case(t['name'],args.directory)
            assert a.shape == (96,d)
            boxes=np.array(cfg['boxes'])
            assert np.any(np.all((a>=boxes[:,None,0])&(a<=boxes[:,None,1]),axis=-1),axis=0).all()
        for t in pairs:
            a,tags,cfg = load_revision(t['name'],args.directory)
            assert (tags!=2).sum()==96 and (tags!=1).sum()==len(t['rows'])
        print(f"{ds:8} {n:7d} rows, {d} dimensions, {len(jobs)} cases, {len(pairs)} revisions verified")


if __name__=='__main__':
    main()
