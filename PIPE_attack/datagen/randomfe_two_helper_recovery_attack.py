# From Embedding-Security/ folder, run `python PIPE_attack/datagen/randomfe_two_helper_recovery_attack.py`
# This is a demonstration of exact recovery of x attack for RandomFE with multiple samples
# In general, one needs ≥ \ceil(m/(m-n)) helpers to recover x
# 
# Here we show an example where two helpers is enough since m - n = 120 and m = 180, 
# so two helpers give a rank 180 system of equations
#
#  c1 = A1 b1 + x  (mod q)        c2 = A2 b2 + x  (mod q)
#
# Attacker knows only the public (m, n, q, A1, A2, c1, c2).  Steps:
#   1. K_i = left kernel of A_i over Z_q   (K_i A_i == 0 mod q, shape (m-n) x m)
#   2. K_i c_i == K_i x  (mod q)          -> m-n linear equations in x per helper
#   3. stack [K1; K2] x == [K1 c1; K2 c2]  -> 2(m-n) = 240 equations, rank m = 180
#   4. Gaussian elimination mod q          -> unique x, then b_i = A_i^{-1}(c_i - x)
#
# x is a REAL quantised facenet embedding (celeba test split), run through the same
# projection + zq_x quantisation as datagen_randomfe_numpy.py

import os
import csv
import json
import glob
import argparse
import numpy as np

ROOT = 'PIPE_attack/datasets/randomfe/celeba/facenet_m180_n60_q130003_scale0.0014_sharedA'
EMB = 'PIPE_attack/datasets/unprotected/celeba/facenet/test/embeddings'


def zq_x(e_proj, q, max_proj, min_proj, scale):
    x = np.floor((e_proj.astype(np.float64) - min_proj) / (max_proj - min_proj) * q).astype(np.int64) % q
    return np.floor(x * scale).astype(np.int64) % q if scale else x


def rref_mod_q(M, q):
    """Row-reduce M over Z_q.  Returns (R, pivot_cols)."""
    M = M.copy() % q
    piv, r = [], 0
    for c in range(M.shape[1]):
        nz = np.nonzero(M[r:, c])[0]
        if not len(nz):
            continue
        M[[r, r + nz[0]]] = M[[r + nz[0], r]]
        M[r] = (M[r] * pow(int(M[r, c]), q - 2, q)) % q
        col = M[:, c].copy(); col[r] = 0
        M = (M - np.outer(col, M[r])) % q
        piv.append(c); r += 1
        if r == M.shape[0]:
            break
    return M, piv


def left_kernel(A, q):
    """Rows spanning {v : v^T A == 0 mod q}."""
    R, piv = rref_mod_q(A.T, q)
    free = [c for c in range(A.shape[0]) if c not in piv]
    K = np.zeros((len(free), A.shape[0]), dtype=np.int64)
    for t, fc in enumerate(free):
        K[t, fc] = 1
        for i, pc in enumerate(piv):
            K[t, pc] = (-R[i, fc]) % q
    return K


def solve_mod_q(M, y, q):
    """Solve M x == y (mod q).  Returns (x, rank); x is None if not unique."""
    R, piv = rref_mod_q(np.hstack([M, y[:, None]]), q)
    n_unk = M.shape[1]
    piv = [p for p in piv if p < n_unk]
    if len(piv) < n_unk:
        return None, len(piv)
    return R[:n_unk, -1].copy(), len(piv)


def main():
    ap = argparse.ArgumentParser(description='two-helper exact-recovery attack on RandomFE helpers')
    ap.add_argument('--seed', choices=['fresh', 'user'], default='fresh',
                    help="how the two enrollments are seeded: 'fresh' = independent A,b each "
                         "enrollment (what base.gen does); 'user' = A,b re-derived from the user id, "
                         "so a re-enrollment reproduces the identical helper")
    args = ap.parse_args()
    pr = json.load(open('PIPE_attack/datagen/randomfe_parameters.json'))['parameters'][2]
    m, n, q = pr['m'], pr['n'], pr['q']
    print(f'params: m={m}  n={n}  q={q}  (q prime: {all(q % d for d in range(2, int(q**.5) + 1))})')

    # --- a real x: one celeba facenet embedding, projected + quantised exactly as datagen does
    P = np.load(f'{ROOT}/projection_matrix.npy')
    f = sorted(glob.glob(f'{EMB}/*.npy'))[0]
    x = zq_x(P @ np.load(f).flatten(), q, pr['max_proj'], pr['min_proj'], pr['scale'])
    print(f'x: from {f.split("/")[-1]}, shape {x.shape}, first 8 = {x[:8].tolist()}')

    # --- two enrollments of the SAME x, each with a fresh public A and fresh secret b (as base.gen does)
    rng = np.random.default_rng(0)
    A1, A2 = rng.integers(0, q, (m, n)), rng.integers(0, q, (m, n))
    b1, b2 = rng.integers(0, q, n), rng.integers(0, q, n)
    c1, c2 = (A1 @ b1 + x) % q, (A2 @ b2 + x) % q

    # ===== attacker: sees only m, n, q, A1, A2, c1, c2 =====
    K1, K2 = left_kernel(A1, q), left_kernel(A2, q)
    assert not ((K1 @ A1) % q).any() and not ((K2 @ A2) % q).any()
    print(f'K1: {K1.shape}, K2: {K2.shape}   (K_i A_i == 0 mod q: True)')

    # one helper: m-n equations, m unknowns -> underdetermined
    _, r1 = solve_mod_q(K1, (K1 @ c1) % q, q)
    print(f'\n1 helper : {K1.shape[0]} equations, rank {r1} < m={m} '
          f'-> x pinned only to a coset of size q^{m - r1}')

    # two helpers: stack the syndromes
    K = np.vstack([K1, K2])
    y = np.concatenate([(K1 @ c1) % q, (K2 @ c2) % q])
    x_hat, r = solve_mod_q(K, y, q)
    print(f'2 helpers: {K.shape[0]} equations, rank {r} = m -> unique solution')
    print(f'  x_hat first 8 = {x_hat[:8].tolist()}')
    print(f'  x_hat == x exactly: {np.array_equal(x_hat, x)}')

    # bonus: with x known, each b_i is the unique solution of A_i b = c_i - x
    b1_hat, _ = solve_mod_q(A1, (c1 - x_hat) % q, q)
    b2_hat, _ = solve_mod_q(A2, (c2 - x_hat) % q, q)
    print(f'  b1, b2 recovered exactly: {np.array_equal(b1_hat, b1)}, {np.array_equal(b2_hat, b2)}')

    # repeat over every test-split identity; --seed chooses how the two enrollments are seeded.
    id_of = {r['img'][:-4]: int(r['id'])
             for r in csv.DictReader(open('PIPE_attack/datasets/celeba/img_id_map.csv'))}

    def enroll(x, uid):
        if args.seed == 'user':                       # A,b derived from the user id -> same every time
            rs = np.random.RandomState(uid)
            A, b = rs.randint(0, q, (m, n)), rs.randint(0, q, n)
        else:                                         # 'fresh': independent draw each enrollment
            A, b = rng.integers(0, q, (m, n)), rng.integers(0, q, n)
        return A, (A @ b + x) % q

    files = sorted(glob.glob(f'{EMB}/*.npy'))
    same_c, ranks, ok = 0, {}, 0
    for f in files:
        nm = os.path.basename(f)[:-4]
        x = zq_x(P @ np.load(f).flatten(), q, pr['max_proj'], pr['min_proj'], pr['scale'])
        A1, c1 = enroll(x, id_of[nm])
        A2, c2 = enroll(x, id_of[nm])
        same_c += int(np.array_equal(c1, c2))
        K1, K2 = left_kernel(A1, q), left_kernel(A2, q)
        xh, r = solve_mod_q(np.vstack([K1, K2]), np.concatenate([(K1 @ c1) % q, (K2 @ c2) % q]), q)
        ranks[r] = ranks.get(r, 0) + 1
        ok += int(xh is not None and np.array_equal(xh, x))
    rank_hist = ', '.join(f'{k}:{v}' for k, v in sorted(ranks.items()))
    print(f'\nseed={args.seed}: {len(files)} identities, two enrollments each')
    print(f'  identical helpers (c1==c2) : {same_c}/{len(files)}')
    print(f'  stacked-system rank (rank:count): {rank_hist}  (unique x needs rank {m})')
    print(f'  exact x recovered          : {ok}/{len(files)}')


if __name__ == '__main__':
    main()
