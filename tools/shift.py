"""Extract the full front-camera training split of SHIFT, streaming JSON."""
import argparse
from collections import Counter
from pathlib import Path
import math
import json
import hashlib
import numpy as np
import pandas as pd
if not __debug__: raise RuntimeError("Run without -O")
if __package__:
    from . import prepare
else:
    import prepare

SHA256 = '5b69ce751db9e1c253b3255770d8cee6049c7537b8e4f3ef0c66c8cb3bce2cec'


def frame_stream(files, sha):
    """One frame at a time. Incomplete frames stay buffered between chunks."""
    buffer = ''
    decoder = json.JSONDecoder()
    start = True
    finished = False
    for path in files:
        with path.open('rb') as inp:
            for chunk in iter(lambda: inp.read(1<<22), b''):
                sha.update(chunk)
                if finished:
                    continue
                buffer += chunk.decode('ascii')
                if start:
                    prefix = '{"frames": ['
                    assert buffer.startswith(prefix)
                    buffer = buffer[len(prefix):]
                    start = False
                offset = 0
                while offset < len(buffer):
                    if buffer[offset] in ', \n\r\t':
                        offset += 1
                        continue
                    if buffer[offset] == ']':
                        finished = True
                        break
                    try:
                        frame, offset = decoder.raw_decode(buffer, offset)
                    except json.JSONDecodeError:
                        # A bounded buffer prevents reading an entire malformed file.
                        if len(buffer)-offset > (1<<24):
                            raise
                        break
                    yield frame
                buffer = buffer[offset:]
    if not finished:
        raise ValueError('Truncated SHIFT annotation stream')


def run(files, seqfile):
    if prepare.digest(seqfile) != 'b652cda2eb70154072b32808cb5339c16005e64582c23a8eb00192eb5916dc4f':
        raise ValueError('Unexpected sequence manifest')
    seq = pd.read_csv(seqfile)
    assert len(seq) == 3000 and seq.video.nunique() == len(seq)
    assert (seq['view']=='front').all()
    seq = seq.set_index('video')
    frames, totals, eligible = Counter(), Counter(), Counter()
    seen = {}
    chosen = {}
    hashes = hashlib.sha256()
    half_angle = .8*math.atan2(640,640)
    for i,frame in enumerate(frame_stream(files, hashes), 1):
        v = frame['videoName']
        assert frame['attributes']['view'] == 'front'
        assert frame['intrinsics']['focal'][0] == 640 and frame['intrinsics']['center'][0] == 640
        assert frame['frameIndex'] == frames[v]
        frames[v] += 1
        for obj in frame['labels']:
            cat = obj['category']
            if cat not in ('pedestrian','car'):
                continue
            totals[cat] += 1
            key = (v, obj['id'])
            if seen.setdefault(key, cat) != cat:
                raise ValueError('Track class changed '+str(key))
            x, y, z = obj['box3d']['location']
            a = math.atan2(x,z)
            if not 5 <= z <= 50 or abs(a) > half_angle:
                continue
            eligible[key] += 1
            id_ = v+'/'+frame['name']+'#'+str(obj['id'])
            rank = hashlib.sha256(id_.encode('utf8')).digest()
            if key not in chosen or rank < chosen[key][0]:
                chosen[key] = (rank, id_, cat, x, y, z, a)
        if i % 100000 == 0:
            print('frames', i, 'eligible tracks',len(chosen), flush=True)
    if hashes.hexdigest() != SHA256:
        raise ValueError('SHIFT mirror SHA-256 mismatch')
    assert set(frames) == set(seq.index) and set(frames.values()) == {500}
    keys = sorted(chosen)
    _, ids, cls, xx, yy, zz, aa = zip(*(chosen[key] for key in keys))
    xyz = np.column_stack((xx,yy,zz))
    groups = [k[0] for k in keys]
    x = np.column_stack(((xyz[:,2] - 5)/45, (np.array(aa)+half_angle)/(2*half_angle)))
    report = dict(source='KevinConnorLee/SHIFT 443326746aa5da4daea2d933033adc50c75b7e7e',
                  split='discrete/videos/train/front', group_key='videoName',
                  frames=sum(frames.values()), videos=len(frames),
                  sha256={'det_3d.json':hashes.hexdigest(), 'seq.csv':prepare.digest(seqfile)},
                  total_labels=totals, total_tracks=dict(Counter(seen.values())),
                  legal_labels=dict(Counter({c:sum(n for k,n in eligible.items() if seen[k]==c)
                                             for c in ['pedestrian','car']})),
                  half_angle_rad=half_angle, axes=['(z-5)/45','(atan2(x,z)+pi/5)/(2*pi/5)'],
                  selector='min sha256(videoName/name#trackId) over legal frames per videoName,trackId')
    meta = seq.loc[groups]
    prepare.save('shift',x,ids,groups,cls,report,xyz=xyz,
                 weather=np.array(meta.start_weather_fine,str),
                 timeofday=np.array(meta.start_timeofday_fine,str),
                 town=np.array(meta.town,str),
                 legal_frames=np.array([eligible[k] for k in keys], np.int32))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('seqfile',type=Path)
    p.add_argument('annotations',nargs='+',type=Path,help='det_3d.json or all ordered byte parts')
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1] / 'data')
    a = p.parse_args()
    prepare.OUT = a.out
    run(a.annotations, a.seqfile)
