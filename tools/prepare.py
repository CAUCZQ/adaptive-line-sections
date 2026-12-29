"""Rebuild normalized training metadata, independent of maps, references and scores."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import math
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'local'
SOURCES = ['arcgis', 'bingmaps', 'flsim', 'ges', 'xplane']


def digest(path):
    with path.open("rb") as inp:
        sha = hashlib.sha256()
        for block in iter(lambda:inp.read(1 << 20), b""):
            sha.update(block)
        return sha.hexdigest()


def save(name, x, ids, group, cls, notes, **extra):
    x = np.asarray(x, dtype=np.float64)
    group, ids, cls = (np.asarray(z, dtype=str) for z in (group, ids, cls))
    assert x.ndim == 2 and np.isfinite(x).all() and np.all((0 <= x) & (x <= 1))
    assert all(t.shape == (len(x),) for t in (group, ids, cls))
    assert len(set(ids)) == len(ids)
    assert all(len(q) == len(x) for q in extra.values())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / (name + '.npz'), x=x, group=group, ids=ids, cls=cls, **extra)
    notes.update(n=len(x), d=x.shape[1], group_count=len(set(group)),
                 classes={str(c): int(v) for c,v in Counter(cls).items()})
    (OUT / (name + '.json')).write_text(
        json.dumps(notes, indent=2, ensure_ascii=False)+'\n', encoding="utf8")
    print(name, x.shape, 'classes', notes['classes'], 'groups', notes['group_count'])


def lard(folder):
    files = [folder / ('metadata_' + s + '_train.csv') for s in SOURCES]
    rows = []
    for source, path in zip(SOURCES, files):
        df = pd.read_csv(path, sep=';', dtype={'runway':str})
        df['row'] = np.arange(len(df))
        df['source'] = source
        rows.append(df)
    d = pd.concat(rows, ignore_index=True)
    d['frame'] = d.image.str.extract(r'_(\d+)_[^/]+\.jpg$')[0].astype(int)
    d['metres'] = d.along_track_distance.abs() * 1852
    d['lat_abs'] = d.lateral_path_angle.abs()
    d['vert'] = -d.vertical_path_angle
    roll_max = np.select([d.metres < 2500, d.metres < 4500], [10, 15], default=30)
    mask = (d.runway_in_cone == 'IN_ODD')
    legal = (mask & d.metres.between(280, 6000) & (d.lat_abs <= 3)
             & d.vert.between(-5.2, -1.8) & (d['roll'].abs() <= roll_max))
    key = ['airport', 'scenario', 'frame']
    assert not d[key].isna().any().any()
    # Several simulators render the same pose. One frame may contain multiple runways.
    # Freeze source order, then pick the in-domain runway nearest the centreline.
    z = (d[legal].sort_values(key+['source','lat_abs','runway','row'],kind='stable')
         .drop_duplicates(key))
    x = np.column_stack(((z.metres-280)/5720, (z.lateral_path_angle+3)/6,
                         (z.vert+5.2)/3.4, (z['roll']+30)/60))
    # A legal upper endpoint may round to 1+ulp in binary64.
    assert np.min(x) >= -1e-14 and np.max(x) <= 1 + 1e-14
    x = np.clip(x, 0, 1)
    report = dict(source='DEEL-AI/LARD_V2 6c5a3818f491395f2b055d6d491d264574a280a1',
                  sha256={f.name:digest(f) for f in files}, raw_rows=len(d),
                  frame_keys=d[key].drop_duplicates().shape[0], in_odd_rows=int(mask.sum()),
                  legal_rows=int(legal.sum()), removed_repeated_legal_rows=int(legal.sum())-len(z),
                  source_counts=z.source.value_counts().to_dict(),
                  axes=['(1852*abs(along_track_distance)-280)/5720',
                        '(lateral_path_angle+3)/6','(-vertical_path_angle+5.2)/3.4',
                        '(roll+30)/60'], group_key='airport',
                  dedup=['airport','scenario','integer frame number'],
                  source_priority=SOURCES)
    save('lard', x, z.image, z.airport, ['runway']*len(z), report,
         source=np.array(z.source, str), row=z.row.to_numpy(), runway=np.array(z.runway, str),
         scene=np.array(z.scenario+'_'+z.frame.astype(str), str))


def causal(folder):
    # The released raw latent scale is [-1,1]. Read correlated observed latents
    # directly, never replace them by draws from the product measure.
    positions, rotations, names, ids, hashes, corrs = [], [], [], [], {}, {}
    for i in range(7):
        path = folder / 'trainset' / f'raw_latents_{i}.npy'
        ref = folder / 'trainset' / f'latents_{i}.npy'
        raw = np.load(path, allow_pickle=False).astype(np.float64)
        assert raw.shape == (36000, 10) and np.max(abs(raw)) <= 1
        hashes[path.name] = digest(path)
        if ref.exists():
            scaled = np.load(ref, allow_pickle=False)
            np.testing.assert_allclose(scaled, raw*np.array([2]*3+[np.pi/2]*7),atol=2e-7)
            hashes[ref.name] = digest(ref)
        corrs[str(i)] = float(np.corrcoef(raw[:,0],raw[:,6])[0,1])
        positions.append((raw[:,[0,1,2,6]]+1)*0.5)
        rotations.append((raw[:,3:6]+1)*0.5)
        names.extend([str(i)] * len(raw))
        ids.extend(f'{i}/{j:05d}' for j in range(len(raw)))
    report = dict(source='Zenodo 4784282, trainset.tar.gz',sha256=hashes,
                  raw_range=[-1,1], axes_zero_based=[0,1,2,6], rotation_zero_based=[3,4,5],
                  empirical_x_spotlight_correlation=corrs, group_key='class/row')
    save('causal', np.vstack(positions), ids, ids, names, report, rotation=np.vstack(rotations))


def tless(folder):
    x, ids, classes, hashes, outside = [], [], [], {}, []
    for i in range(1,31):
        path = folder/'train_primesense'/f'{i:06d}'/'scene_gt.json'
        hashes[path.relative_to(folder).as_posix()] = digest(path)
        gt = json.loads(path.read_bytes())
        assert len(gt) == (648 if i in (19,20) else 1296)
        for frame, objects in sorted(gt.items(), key=lambda item: int(item[0])):
            rec, = objects
            assert rec['obj_id'] == i
            rotation = np.array(rec['cam_R_m2c']).reshape(3,3)
            centre = -rotation.T @ rec['cam_t_m2c']
            u = (math.atan2(centre[1],centre[0]) / (2*math.pi)) % 1
            v = (1 + centre[2] / np.linalg.norm(centre)) / 2
            key = f'{i:06d}/{int(frame):06d}'
            if i in (19,20) and v < .5:
                outside.append(key)
                continue
            x.append([u,v])
            ids.append(key)
            classes.append(str(i))
    report = dict(source='bop-benchmark/tless 5fd309a04476a842d93abfb584fba9ee7caecdf1',
                  sha256=hashes, sensor='primesense', raw_rows=28*1296+2*648,
                  outside_declared_hemisphere=outside, periodic_axis=0,
                  upper_hemisphere_only=[19,20], group_key='object')
    save('tless', x, ids, classes, classes, report)


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=['lard','causal','tless'])
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,default=OUT)
    a = p.parse_args()
    OUT = a.out
    {'lard':lard,'causal':causal,'tless':tless}[a.dataset](a.folder)
