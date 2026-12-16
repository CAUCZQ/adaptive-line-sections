"""Read-only validation for packaged data, optionally against files after a rebuild."""
import argparse
from pathlib import Path
import json
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'data' / 'real'


def check(name, other=None):
    card = json.loads((ROOT/(name+'.json')).read_text(encoding='utf8'))
    with np.load(ROOT/(name+'.npz'), allow_pickle=False) as z:
        d = {key: z[key] for key in z.files}
    x, ids, groups, cls = (d[k] for k in ('x','ids','group','cls'))
    assert x.shape == (card['n'],card['d'])
    assert x.dtype == np.float64 and np.isfinite(x).all()
    assert np.all((x>=0)&(x<=1))
    assert len(set(ids)) == len(ids) == len(groups) == len(cls) == len(x)
    assert Counter(cls) == card['classes']
    assert len(set(groups)) == card['group_count']
    if name == 'causal':
        assert d['rotation'].shape == (len(x),3)
        assert np.all(abs(2*d['rotation']-1) <= 1)
        assert np.array_equal(groups, ids)
        correlations = [np.corrcoef(x[cls==str(i),0],x[cls==str(i),3])[0,1] for i in range(7)]
        assert abs(correlations[0]) < .05
        assert np.all(np.array(correlations[1:])*[-1,-1,1,1,-1,1] > .7)
    elif name == 'lard':
        assert len(set(zip(groups,d['scene']))) == len(x)
        metres, roll = x[:,0]*5720+280, x[:,3]*60-30
        limit = np.select([metres<2500,metres<4500],[10,15],default=30)
        assert np.all(abs(roll) <= limit+1e-12)
    elif name == 'tless':
        assert len(x)+len(card['outside_declared_hemisphere']) == card['raw_rows']
        assert np.all(x[np.isin(cls,['19','20']),1] >= .5)
        assert np.array_equal(groups, cls)
    elif name == 'shift':
        assert len(set((v,k.split('#')[-1]) for v,k in zip(groups,ids))) == len(x)
        assert np.all((d['legal_frames']>=1)&(d['legal_frames']<=500))
        xyz = d['xyz']
        np.testing.assert_allclose(x[:,0],(xyz[:,2]-5)/45)
        np.testing.assert_allclose(x[:,1],.5+np.arctan2(xyz[:,0],xyz[:,2])/(.4*np.pi))
        assert int(d['legal_frames'].sum()) == sum(card['legal_labels'].values())
    if other:
        with np.load(other/(name+'.npz'),allow_pickle=False) as restored:
            assert set(restored.files) == set(d)
            for key, value in d.items():
                if value.dtype.kind == 'f':
                    np.testing.assert_allclose(value,restored[key],rtol=0,atol=2e-14)
                else:
                    np.testing.assert_array_equal(value,restored[key])
    print(name, len(x), 'PASS')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets',nargs='*',default=['causal','tless','lard','shift'])
    parser.add_argument('--compare',type=Path)
    args=parser.parse_args()
    for name in args.datasets:
        check(name,args.compare)
