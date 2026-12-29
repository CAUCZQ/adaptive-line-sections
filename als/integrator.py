"""ALS residual integration. Fraction relative to the full admissible domain."""
import numpy as np, ctypes as ct,os,hashlib,subprocess
from pathlib import Path
from functools import lru_cache
from scipy.stats import qmc


@lru_cache(None)
def native():
    src=Path(__file__).with_name('residual.cpp')
    dst=src.with_name('_residual_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run([os.environ.get('CXX','g++'),'-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(tmp)],check=True)
        os.replace(tmp,dst)
    lib=ct.CDLL(str(dst));P,I,D=ct.c_void_p,ct.c_int,ct.c_double
    lib.sample.argtypes=[P,I,P,I,P];lib.sample.restype=D
    lib.integrate_cells.argtypes=[P,I,I,P,I,I,P,I,D,P,I,I,I,P];lib.integrate_cells.restype=D
    return lib
