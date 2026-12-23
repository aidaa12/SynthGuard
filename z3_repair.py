"""Solver-based repair for SynthGuard, compared with the dynamic program.

Repair is encoded as weighted MaxSAT and solved with Z3's optimizer (nuZ).
One Boolean says "note i has pitch q", another says "note i has duration d".
The rules of the specification are hard clauses. Each choice that differs from
the draft violates one soft clause whose weight is its edit cost, so the
minimum total weight is the minimum of C(x, y).

Uses the saved model; does not retrain or overwrite the original results.
Run: python z3_repair.py      (needs: pip install z3-solver)
"""
import statistics as st, time
from collections import Counter
import numpy as np, pandas as pd, torch, z3
import synthguard as s


def repair_z3(seq, spec, equal=(), max_repeat=None):
    """equal: pairs of 0-based positions that must share a pitch.
    max_repeat: how often any single pitch may occur in the melody."""
    notes = s.decode(seq); n = len(notes); P = spec.pitches(); D = spec.allowed_durations
    opt = z3.Optimize()
    X = [{q: z3.Bool(f'x_{i}_{q}') for q in P} for i in range(n)]
    Y = [{d: z3.Bool(f'y_{i}_{d}') for d in D} for i in range(n)]
    for i, (p, dur) in enumerate(notes):
        for var in (X[i], Y[i]):
            opt.add(z3.PbEq([(b, 1) for b in var.values()], 1))
        for q in P:
            if q != p: opt.add_soft(z3.Not(X[i][q]), abs(p - q))
        for d in D:
            if d != dur: opt.add_soft(z3.Not(Y[i][d]), int(4 * abs(d - dur)))
    for i in range(n - 1):
        for q in P:
            for r in P:
                if abs(q - r) > spec.leap: opt.add(z3.Or(z3.Not(X[i][q]), z3.Not(X[i+1][r])))
    if spec.require_tonic: opt.add(z3.Or([X[-1][q] for q in spec.ending()]))
    for a, b in equal:
        for q in P: opt.add(X[a][q] == X[b][q])
    if max_repeat is not None:
        for q in P: opt.add(z3.PbLe([(X[i][q], 1) for i in range(n)], max_repeat))
    if opt.check() != z3.sat: return None, None
    m = opt.model()
    out = [s.TOKEN_INDEX[(next(q for q in P if z3.is_true(m[X[i][q]])),
                          next(d for d in D if z3.is_true(m[Y[i][d]])))] for i in range(n)]
    return out, sum(s.price(a, b) for a, b in zip(notes, s.decode(out)))


def pitches(seq): return tuple(p for p, _ in s.decode(seq))


def equal_reference(seq, spec, a, b):
    """Independent optimum for 'note a = note b': run a DP once per shared pitch."""
    notes = s.decode(seq); P = spec.pitches(); best = float('inf')
    dcost = sum(min(4*abs(d-e) for e in spec.allowed_durations) for _, d in notes)
    for v in P:
        F = None
        for i, (p, _) in enumerate(notes):
            ok = [q for q in P if i not in (a, b) or q == v]
            if i == len(notes)-1 and spec.require_tonic: ok = [q for q in ok if q in spec.ending()]
            F = {q: abs(p-q) + (0 if F is None else min((F[r] for r in F if abs(q-r) <= spec.leap), default=float('inf'))) for q in ok}
        best = min([best, *F.values()])
    return best + dcost


def main():
    torch.set_num_threads(1)
    model = s.TinyGRU()
    model.load_state_dict(torch.load(s.ROOT/'results'/'model.pt', map_location='cpu', weights_only=False)['state'])
    model.eval()
    raws = [model.sample(seed=100_000 + 101*t)[0] for t in range(300)]
    old = pd.read_csv(s.ROOT/'results'/'trial_results.csv')
    rows = []
    print('A. DP vs Z3 (300 drafts per regime)')
    for spec in s.SPECS:
        for t, x in enumerate(raws):
            t0 = time.perf_counter(); a, ca = s.repair_dp(x, spec); t1 = time.perf_counter()
            b, cb = repair_z3(x, spec); t2 = time.perf_counter()
            assert s.valid(b, spec)
            rows.append(dict(spec=spec.name, trial=t, dp_cost=ca, z3_cost=cb, dp_ms=1e3*(t1-t0), z3_ms=1e3*(t2-t1),
                             same=a == b, dp=pitches(a), z3=pitches(b)))
        g = [r for r in rows if r['spec'] == spec.name]
        saved = old[(old.spec == spec.name) & (old.method == 'repair')].sort_values('trial').editcost.to_numpy()
        print(spec.name, 'equal cost', sum(abs(r['dp_cost']-r['z3_cost']) < 1e-9 for r in g),
              '| DP cost equals saved results', int(np.isclose(saved, [r['dp_cost'] for r in g]).sum()),
              '| same melody', sum(r['same'] for r in g),
              '| median ms DP %.3f Z3 %.2f' % (st.median(r['dp_ms'] for r in g), st.median(r['z3_ms'] for r in g)),
              '| unique DP', len({r['dp'] for r in g}), 'Z3', len({r['z3'] for r in g}), flush=True)
    pd.DataFrame(rows).to_csv(s.ROOT/'results'/'z3_results.csv', index=False)

    print('B. Rules that link distant notes (Z3 only)')
    for spec in s.SPECS[1:]:
        base = [s.repair_dp(x, spec) for x in raws]
        for name, kw, holds in [('note3=note7', dict(equal=[(2, 6)]), lambda p: p[2] == p[6]),
                                ('pitch at most twice', dict(max_repeat=2), lambda p: max(Counter(p).values()) <= 2)]:
            res = []; ms = []
            for x in raws:
                t0 = time.perf_counter(); res.append(repair_z3(x, spec, **kw)); ms.append(1e3*(time.perf_counter()-t0))
            assert all(o is not None and s.valid(o, spec) and holds(pitches(o)) for o, _ in res)
            assert all(c >= b[1]-1e-9 for (_, c), b in zip(res, base))
            extra = ''
            if 'equal' in kw:
                extra = '| matches per-pitch DP %d' % sum(abs(c-equal_reference(x, spec, 2, 6)) < 1e-9 for x, (_, c) in zip(raws, res))
            print(spec.name, name, 'solved', len(res), '| plain DP already satisfies', sum(holds(pitches(o)) for o, _ in base),
                  '| mean cost %.2f -> %.2f' % (np.mean([c for _, c in base]), np.mean([c for _, c in res])),
                  '| median ms %.2f' % st.median(ms), extra, flush=True)

    print('C. Clipping only (strict window 60-72, no other rule)')
    for name, f in [('raw', lambda p: p), ('clip to window', lambda p: tuple(min(72, q) for q in p))]:
        print(name, 'unique', len({f(pitches(x)) for x in raws}))
    strict = s.SPECS[2]
    for name, sp in [('window+scale', s.Spec('w', 60, 72, 99, False)), ('window+scale+leap', s.Spec('wl', 60, 72, 5, False)),
                     ('window+scale+final C', s.Spec('wc', 60, 72, 99, True)), ('leap+final C, no window', s.Spec('lc', 60, 79, 5, True)),
                     ('strict', strict)]:
        print('repair', name, 'unique', len({pitches(s.repair_dp(x, sp)[0]) for x in raws}))
    print('raw melodies with a note above 72:', sum(max(pitches(x)) > 72 for x in raws),
          '| share of notes above 72: %.3f' % np.mean([p > 72 for x in raws for p in pitches(x)]))

    print('D. Masking vs the model conditioned on validity (20,000 seeds, uncapped rejection)')
    fresh = [model.sample(seed=k)[0] for k in range(1_000_000, 1_020_000)]
    rng = np.random.default_rng(0)
    for spec in s.SPECS[1:]:
        ok = [x for x in fresh if s.valid(x, spec)]
        lp = [model.score('C', x) for x in ok]
        uniq = [len({pitches(ok[j]) for j in rng.choice(len(ok), 300, replace=False)})/300 for _ in range(1000)]
        mk = [model.sample(seed=100_000+101*t, allowed=s.token_mask(spec))[0] for t in range(300)]
        ml = [model.score('C', x) for x in mk]
        print(spec.name, 'valid', len(ok), '| logprob conditional %.3f (se %.3f) masked %.3f (se %.3f)' %
              (np.mean(lp), np.std(lp)/len(lp)**.5, np.mean(ml), np.std(ml)/300**.5),
              '| unique per 300: conditional %.3f [%.3f, %.3f] masked %.3f' %
              (np.mean(uniq), *np.percentile(uniq, [2.5, 97.5]), len({pitches(x) for x in mk})/300), flush=True)


if __name__ == '__main__':
    main()
