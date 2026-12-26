"""CPU verification for a completed PB428 run. Never rebuild a graph or resample a pose."""
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import os

import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from bench import DATA, D, IDS, MODELS, R, TEST, W, dump, path, paths, read, read_config, sha, weights


def check_backbones():
    import torch
    from sigmadesign.joint.native import native_model_state, read_native_checkpoint
    from sigmadock.net.model import EquiformerV2

    torch.set_num_threads(1)
    files = weights()
    assert all(sha(p) == h for p, h in files)
    doc = read_native_checkpoint(files[0][0])
    bb = EquiformerV2(**doc['hyper_parameters']['equiformer_config']).eval().requires_grad_(False)
    params = dict(bb.named_parameters())
    assert len(params) == 948

    def backbone(file):
        state = torch.load(file, map_location='cpu', weights_only=False)['model']
        prefix = 'denoiser.model.'
        return {k[len(prefix):]: t for k, t in state.items() if k.startswith(prefix)}

    for i, (file, _) in enumerate(files):
        state = backbone(file) if i else native_model_state(doc, ema=True)
        bb.load_state_dict(state, strict=True)
        assert all(state[k].dtype == torch.float32 and torch.isfinite(state[k]).all() for k in params)
        if i == 1:
            v3 = D / 'm26_pepeditor_v3_mpnn_esm2'
            lock = read(v3 / 'DECISION_LOCK.json')
            other = v3 / '.work/best_m26_unified.pt'
            assert lock['init'] == files[1][1] and sha(other) == lock['sha256']
            frozen = backbone(other)
            assert state.keys() == frozen.keys()
            for k, tensor in state.items():
                t = frozen[k]
                assert t.shape == tensor.shape and t.dtype == tensor.dtype
                assert t.contiguous().numpy().tobytes() == tensor.contiguous().numpy().tobytes(), k
    return dict(parameter_tensors=len(params), parameters=sum(p.numel() for p in params.values()),
                strict_models=len(files), fp32=True, m26_sha=lock['sha256'],
                m25_m26_identical_state_entries=len(frozen))


def replay(pb, pred, reference, pdb, rec, protein_hash):
    # Reproduce the full redock module sequence, including preprocessing before RMSD.
    cache = W / 'replay' / pred.relative_to(W).with_suffix('.json')
    inputs = [sha(pred), sha(reference), protein_hash, version('posebusters'), version('rdkit')]
    saved = read(cache) if cache.is_file() else {}
    if saved.get('inputs') != inputs:
        result = pb.bust(pred, reference, pdb, full_report=True).iloc[0]
        flags = {c: None if v != v else bool(v) for c, v in result.iloc[:28].items()}
        saved = dict(inputs=inputs, rmsd=float(result.rmsd), checks=flags)
        dump(cache, saved)
    assert list(saved['checks']) == list(rec['checks']) and saved['checks'] == rec['checks'], pred
    assert abs(saved['rmsd'] - rec['rmsd']) < 1e-8, (pred, saved['rmsd'], rec['rmsd'])


def verify_complex(k):
    from posebusters.tools.loading import safe_load_mol, safe_supply_mols
    from posebusters import PoseBusters

    lig, pdb = paths(k)
    hashes = [sha(lig), sha(pdb)]
    reference = W / 'inputs' / k / '0/ref.sdf'
    truth = safe_load_mol(reference, sanitize=False, load_all=True, cleanup=False, assign_stereo=False)
    ref_xyz = truth.GetConformer().GetPositions()
    assert any(m is not None and m.GetNumAtoms() == len(ref_xyz) and
               np.allclose(m.GetConformer().GetPositions(), ref_xyz, rtol=0, atol=1e-4)
               for m in Chem.SDMolSupplier(str(lig), sanitize=False)), k
    prot = Chem.MolFromPDBFile(str(pdb), sanitize=False, proximityBonding=False)
    indices = [a.GetIdx() for a in prot.GetAtoms() if a.GetAtomicNum() > 1 and
               a.GetPDBResidueInfo().GetResidueName().strip() not in ('HOH', 'WAT')]
    tree = cKDTree(prot.GetConformer().GetPositions()[indices])
    pb = PoseBusters(config='redock', max_workers=0)
    for mod in pb.config['modules']:
        if mod['function'] == 'energy_ratio':
            mod['parameters']['num_threads'] = 1
    n_graph = n_pred = n_redock = 0
    priors = set()
    for s in range(5):
        loc = W / 'inputs' / k / str(s)
        assert sha(loc / 'ref.sdf') == sha(reference)
        if (loc / 'failed.json').exists():
            assert read(loc / 'failed.json')['stage'] == 'input'
            assert not (loc / 'meta.json').exists()
            continue
        meta = read(loc / 'meta.json')
        assert hashes == meta['input_sha'] and sha(reference) == meta['reference']
        assert sha(loc / 'graph.pt') == meta['graph']
        start = Chem.Mol((loc / 'lig.bin').read_bytes())
        assert start.GetNumHeavyAtoms() == start.GetNumAtoms() == meta['n']
        delta = np.sqrt(((start.GetConformer().GetPositions() - ref_xyz)**2).sum(1).mean())
        assert delta > 0.1 and abs(delta - meta['initial_rmsd']) < 1e-4
        n_graph += 1
        paired = set()
        for m in (MODELS if s == 0 else MODELS[:2]):
            p = path(k, s, m, 40)
            if (p / 'failed.json').exists():
                continue
            pred = p / 'pred.sdf'
            rec = read(p / 'pb.json')
            assert all(rec[a] == b for a, b in read(p / 'pred.json').items())
            assert (rec['id'], rec['sample'], rec['model'], rec['grid']) == (k, s, m, 40)
            assert rec['graph'] == meta['graph'] and rec['error'] < 1e-4
            paired.add(rec['prior_sha'])
            rank = read(p / 'rank.json')
            assert sha(pred) == rank['sha'] == rec['sha']
            pose, = safe_supply_mols(pred, sanitize=False, cleanup=False, assign_stereo=False)
            distances = tree.query(pose.GetConformer().GetPositions())[0]
            score = (np.exp(-((distances-3.7)/1.2)**2)-4*np.maximum(0, 2.7-distances)**2).mean()
            assert abs(score-rank['score']) < 1e-10, (k, s, m, 'rank')
            replay(pb, pred, reference, pdb, rec, hashes[1])
            n_pred += 1
            n_redock += 1
            if k in TEST and s == 0 and m in MODELS[:2]:
                alt = path(k, s, m, 17)
                replay(pb, alt / 'pred.sdf', reference, pdb, read(alt / 'pb.json'), hashes[1])
                n_redock += 1
        assert len(paired) <= 1 and not priors.intersection(paired)
        priors.update(paired)
    return n_graph, n_pred, n_redock


def verify(pre):
    assert __debug__ and not os.getenv('CUDA_VISIBLE_DEVICES')
    assert pre['passed'] and pre['training'] == 0 and pre['config'] == read_config()
    assert pre['version'] == version('posebusters') == '0.6.5'
    assert pre['rdkit'] == version('rdkit')
    assert pre['models'] == dict(zip(MODELS, [h for _, h in weights()]))
    roster = (DATA.parent / 'posebusters_benchmark_set_ids.txt').read_text().split()
    assert sorted(roster) == IDS and len(IDS) == pre['count'] == 428
    assert sum(p.is_file() for p in DATA.glob('*/*')) == pre['files'] == 1712
    assert list(pre['inputs']) == TEST and len(pre['rows']) == 40
    assert {(r['id'], r['model'], r['grid']) for r in pre['rows']} == {
        (k, m, g) for k in TEST for m in MODELS[:2] for g in (17, 40)}
    for r in pre['rows']:
        p = path(r['id'], 0, r['model'], r['grid'])
        assert r == read(p / 'pb.json') and r['sha'] == sha(p / 'pred.sdf')
        assert r['graph'] == pre['inputs'][r['id']]['graph']
    for k in TEST:
        assert len({r['prior_sha'] for r in pre['rows'] if r['id'] == k}) == 1
        assert read(W / 'inputs' / k / '0/meta.json') == pre['inputs'][k]
    print('Checking source files, graphs, predictions, rankings and PoseBusters on CPU')
    with ProcessPoolExecutor(max_workers=24) as pool:
        graphs, preds, replayed = map(sum, zip(*pool.map(verify_complex, IDS)))
    assert replayed == preds + 20
    print('Checking four frozen backbones and M2.6 on CPU')
    return dict(graphs_verified=graphs, ranks_recomputed=preds, rmsds_recomputed=preds,
                redock_replayed=replayed, preflight_poses_verified=len(pre['rows']),
                backbones=check_backbones())


def verify_tables():
    """Check the published CSVs independently of the in-memory aggregation."""
    import math
    import pandas as pd

    def table(name):
        return pd.read_csv(R / f'PB428_{name}.csv', float_precision='round_trip')

    raw = table('PER_COMPLEX')
    assert len(raw) == 5136 and not raw.duplicated(['id', 'model', 'sample']).any()
    assert (raw.grid == 40).all()
    ok = raw.processed == 1
    flags = list(read(R / 'PREFLIGHT_PB428.json')['rows'][0]['checks'])[:-1]
    assert (ok == raw.rmsd.notna()).all()
    assert (raw.valid == (ok & raw[flags].eq(1).all(axis=1))).all()
    for field, cutoff in [('lt1', 1), ('hit', 2), ('lt5', 5)]:
        assert (raw[field] == (raw.rmsd < cutoff)).all()
    assert (raw.combined == raw.valid * raw.hit).all()
    assert (raw['Random-1'] == (raw['sample'] == 0)).all()
    for mode, field, ascending in [('Top-1', 'rank', False), ('Oracle-5', 'rmsd', True)]:
        candidates = raw[raw.model.isin(MODELS[:2])]
        expected = candidates.sort_values([field, 'sample'], ascending=[ascending, True])
        winners = expected.drop_duplicates(['id', 'model']).index
        assert set(raw.index[raw[mode] == 1]) == set(winners)

    panels = {}
    for row in table('ARM_SUMMARY').to_dict('records'):
        m, mode = row['model'], row['mode']
        part = raw[(raw.model == m) & (raw[mode] == 1)].set_index('id').sort_index()
        assert list(part.index) == IDS and row['n'] == 428
        assert part.processed.sum() == row['processed_ok']
        for field in ['lt1', 'hit', 'combined', 'valid', 'lt5']:
            assert part[field].sum() == row[field + '_n'] and part[field].mean() == row[field]
        for key, value in [('median', part.rmsd.median()), ('mean', part.rmsd.mean()),
                           ('p75', part.rmsd.quantile(.75))]:
            assert math.isclose(value, row[key], abs_tol=1e-12)
        panels[m, mode] = part
    ci = table('PAIRED_CI').to_dict('records')
    assert len(panels) == 8 and len(ci) == 15
    draws = np.random.default_rng(642011).choice(428, size=(2000, 428))
    for r in ci:
        a, b = (panels[r[f], r['mode']][r['metric']] for f in ('model', 'reference'))
        delta = (a-b).to_numpy()
        left, right = int((delta == 1).sum()), int((delta == -1).sum())
        n = left + right
        exact = min(1., 2 * sum(math.comb(n, k) for k in range(min(left, right)+1)) / 2**n)
        assert (r['draws'], r['seed'], r['only_a'], r['only_b']) == (2000, 642011, left, right)
        assert math.isclose(exact, r['p'], rel_tol=1e-10)
        interval = np.percentile(delta[draws].sum(axis=1)/428, [2.5, 97.5])
        assert delta.mean() == r['delta'] and np.allclose(interval, [r['lo'], r['hi']], atol=1e-12, rtol=0)
    return dict(arms=len(panels), paired_tests=len(ci), selection_flags=True, denominators=428)


if __name__ == '__main__':
    print(verify(read(R / 'PREFLIGHT_PB428.json')))
