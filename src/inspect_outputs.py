from pathlib import Path
import numpy as np
import os

base = Path(__file__).parent
files = {
    'neuro_pred': base / 'NeuroIncept' / 'predicted.npy',
    'neuro_orig': base / 'NeuroIncept' / 'original.npy',
    'fcn': base / 'FCN' / 'predicted.npy',
    'cnn': base / 'CNN' / 'predicted.npy',
}

for name, p in files.items():
    print(name, str(p))
    if not p.exists():
        print('  MISSING')
        continue
    a = np.load(p)
    print('  dtype=', a.dtype)
    print('  shape=', a.shape)
    print('  size=', a.size)
    print('  ndim=', a.ndim)
    print()
