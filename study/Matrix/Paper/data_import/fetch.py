"""Retrieve only training metadata and rebuild the packaged arrays.

Source hashes from the packaged cards must match before the reconstructed data
are accepted. The local destination must be outside the packaged data directory.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
if __package__:
    from . import prepare, shift
else:
    import prepare, shift

HF = 'https://huggingface.co/datasets/'
LARD = HF+'DEEL-AI/LARD_V2/resolve/6c5a3818f491395f2b055d6d491d264574a280a1/'
TLESS = HF+'bop-benchmark/tless/resolve/5fd309a04476a842d93abfb584fba9ee7caecdf1/tless_train_primesense.zip'
SHIFT = HF+'KevinConnorLee/SHIFT/resolve/443326746aa5da4daea2d933033adc50c75b7e7e/discrete/videos/train/front/'
CAUS = 'https://zenodo.org/records/4784282/files/trainset.tar.gz'
CARDS = prepare.OUT


def get(url, span=None):
    headers = {'Accept-Encoding':'identity'}
    if span:
        low, high = span
        headers['Range'] = f'bytes={low}-{high}'
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=180) as res:
                if span and (res.status != 206 or not res.headers.get('Content-Range','').startswith(f'bytes {low}-{high}/')):
                    raise ValueError('Host did not honor byte range')
                b = res.read()
                if span and len(b) != high-low+1:
                    raise ValueError('Incomplete range')
                return b
        except (OSError,ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def checked(path, data, expected_sha):
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError('Unexpected source SHA-256, '+path.name)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)


def lard(folder, hashes, jobs):
    for name, value in hashes.items():
        checked(folder / name, get(LARD+name), value)
    prepare.lard(folder)


def causal(folder, hashes, jobs):
    # This specific .tar.gz places all .npy members at the end. The hashed
    # 48 MB tail includes a stored DEFLATE block at offset 1195222 (LEN).
    # Decode starting there. A second independent start yields the same
    # metadata. All retained members additionally have individual SHA-256s.
    end = 8296167108
    n = 12_000_000
    spans = [(end-i*n,end-(i-1)*n-1) for i in (4,3,2,1)]
    with ThreadPoolExecutor(jobs) as pool:
        data = b''.join(pool.map(lambda r:get(CAUS,r),spans))
    expected_tail = '326637d915f37c6a96e39b755f6480508e7d9c3e2b26d14f1d4cad86f15be3af'
    if hashlib.sha256(data).hexdigest() != expected_tail:
        raise ValueError('Unexpected Zenodo tail hash')
    def recover(offset):
        dec = zlib.decompressobj(-15,zdict=bytes(32768))
        raw = dec.decompress(b'\x00'+data[offset:])
        if not dec.eof:
            raise ValueError('Incomplete DEFLATE stream')
        begin = raw.index(b'trainset/latents_0.npy')
        if begin < 32768:
            raise ValueError('Unsupported byte layout')
        return raw[begin:]
    members = recover(1195222)
    if members != recover(4856756):
        raise ValueError('Two independent starts disagree')
    with tarfile.open(fileobj=io.BytesIO(members),mode='r:') as archive:
        for name, value in hashes.items():
            checked(folder/'trainset'/name,archive.extractfile('trainset/'+name).read(),value)
    prepare.causal(folder)


def tless(folder, hashes, jobs):
    # Only the central directory and the local records for 30 pose files.
    # Use ZipFile to check the original CRC for every individual record.
    end = 2486152818
    begin = 2460000000
    tail = get(TLESS,(begin,end-1))
    with tempfile.TemporaryFile() as backing:
        backing.seek(begin)
        backing.write(tail)
        with zipfile.ZipFile(backing) as archive:
            members = [archive.getinfo(name) for name in hashes]
            def part(rec):
                offset = rec.header_offset
                return get(TLESS,(offset,offset+rec.compress_size+120))
            with ThreadPoolExecutor(jobs) as pool:
                for rec, buf in zip(members, pool.map(part,members)):
                    backing.seek(rec.header_offset)
                    backing.write(buf)
                    checked(folder/rec.filename,archive.read(rec),hashes[rec.filename])
    prepare.tless(folder)


def shift_data(folder, hashes, jobs):
    # The JSON spans 6.5 GB. Cache in ordered chunks for resumable downloads.
    seqfile = folder/'seq.csv'
    checked(seqfile, get(SHIFT+'seq.csv'), hashes['seq.csv'])
    n = 6495039100
    step = 40_000_000
    cache = folder/'shift_parts'
    cache.mkdir(exist_ok=True)
    def part(start):
        path = cache/f'{start//step:03d}.part'
        end = min(n,start+step)-1
        if not path.is_file() or path.stat().st_size != end-start+1:
            path.write_bytes(get(SHIFT+'det_3d.json',(start,end)))
        return path
    with ThreadPoolExecutor(jobs) as pool:
        shift.run(pool.map(part, range(0,n,step)),seqfile)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=['lard','causal','tless','shift','all'])
    p.add_argument('folder',type=Path)
    p.add_argument('--jobs',type=int,default=3)
    a = p.parse_args()
    if a.jobs < 1:
        p.error('positive --jobs required')
    root = a.folder.resolve()
    if root.is_relative_to(CARDS.resolve()):
        p.error('choose a separate working directory')
    root.mkdir(parents=True,exist_ok=True)
    prepare.OUT = root/'rebuilt'
    for name, func in [('lard',lard),('causal',causal),('tless',tless),('shift',shift_data)]:
        if a.dataset in ('all',name):
            card = json.loads((CARDS/(name+'.json')).read_text(encoding='utf8'))
            func(root,card['sha256'],a.jobs)
