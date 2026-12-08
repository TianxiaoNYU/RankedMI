"""Wall-clock time of rankedmi on synthetic sections (uniform positions, 30 populations with spatial patches).

Usage: python benchmarks/runtime.py [--sizes 10000 100000 1000000]
"""
import argparse
import platform
import time
import numpy as np
import rankedmi as rmi


def section(n, K=30, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.random((n, 2))*np.sqrt(n)/100           # about 10,000 cells per unit area, as in a tissue section
    centers = rng.random((K, 2))*xy.max()
    labels = np.empty(n, int)
    for start in range(0, n, 100_000):                  # nearest patch centre, blurred by random noise
        block = xy[start:start+100_000]
        noise = rng.exponential(.5, (len(block), K))*xy.max()**2/K
        labels[start:start+100_000] = np.argmin(((block[:, None, :]-centers[None])**2).sum(-1)+noise, axis=1)
    return xy, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', nargs='+', type=int, default=[10_000, 100_000, 1_000_000])
    args = parser.parse_args()
    print(f'python {platform.python_version()}, numpy {np.__version__}, {platform.processor() or platform.machine()}')
    for n in args.sizes:
        xy, labels = section(n)
        start = time.perf_counter()
        p = rmi.profile(xy, labels, k=10)
        print(f'{n:>9,} cells, K = {p.K}: profile {time.perf_counter()-start:6.2f} s', flush=True)
    rng = np.random.default_rng(1)
    profiles = [np.sort(rng.random(rng.integers(10, 60))) for _ in range(1000)]
    start = time.perf_counter()
    d = rmi.distance_matrix(profiles, mode='centered')
    print(f'1,000 profiles (K = 10-59): all {d.shape[0]*(d.shape[0]-1)//2:,} exact W2 distances '
          f'{time.perf_counter()-start:6.2f} s')
    start = time.perf_counter()
    res = rmi.group_test(profiles[:200], np.repeat([0, 1], 100), permutations=999)
    print(f'group test, 200 profiles, 999 permutations: {time.perf_counter()-start:6.2f} s (p = {res.pvalue:.3f})')


if __name__ == '__main__':
    main()
