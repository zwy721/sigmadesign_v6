"""Check the public research archive with the Python standard library."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs/v6_1_decoration'


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(name):
    with (RUN / name).open(encoding='utf8', newline='') as stream:
        yield from csv.DictReader(stream)


def main():
    manifest = (ROOT / 'ARTIFACTS.sha256').read_text().splitlines()
    for line in manifest:
        expected, name = line.split('  ', 1)
        require(digest(ROOT / name) == expected, name)
    changes = load(ROOT / 'PUBLICATION.json')['changed']
    for name, pair in changes.items():
        require(digest(ROOT / name) == pair['published_sha256'], name)
    result = load(RUN / 'RESULTS.json')
    require(digest(RUN / 'best_decoration.pt') == result['checkpoint_sha256'], 'decoder')
    require(load(RUN / 'UNIT_TESTS.json')['passed'], 'unit tests')
    require(load(RUN / 'SE3_DIAGNOSIS.json')['passed'], 'SE(3)')
    audit = load(RUN / 'SPLIT_AUDIT.json')
    require(not any(audit['overlap'].values()), 'overlap audit')
    require(digest(ROOT / 'runs/v6_0_audit/VOCAB_LOCK.json') == audit['lock_sha256'], 'vocabulary')
    parents = {r['graph']: r for r in rows('parents.csv')}
    require(len({p['canonical_sha256'] for p in parents.values()}) == len(parents), 'duplicate parents')
    require(not set(parents).intersection(map(str, audit['excluded_test_graphs'])), 'test parents')
    pairs = {r['id']: r for r in rows('pairs.csv')}
    groups = {}
    for split in ('train', 'val_unseen_parents'):
        ids = {i for i, p in pairs.items() if p['split'] == split}
        graphs = {pairs[i]['graph'] for i in ids}
        require(len(ids) == audit[split]['pairs'] and len(graphs) == audit[split]['parents'], split)
        require(all(parents[g]['split'] == split for g in graphs), 'parent assignments')
        groups[split] = ids
    seen = set()
    with (RUN / 'train.jsonl').open() as stream:
        for n, line in enumerate(stream, 1):
            entry = json.loads(line)
            require(entry['step'] == n, 'training log')
            seen.update(map(str, entry['ids']))
    require(n == result['steps'] and seen == groups['train'], 'training membership')
    milestones = sorted(RUN.glob('val_*.json'))
    require(len(milestones) == n // 2000, 'validation count')
    scores = [load(p) for p in milestones]
    best = max(range(len(scores)), key=lambda i: scores[i]['pr_auc'] + scores[i]['macro_f1'])
    require(result['best_step'] == (best + 1) * 2000, 'best step')
    require(scores[best] == result['normal'], 'normal evaluation')
    perm = list(rows('shuffle.csv'))
    val = groups['val_unseen_parents']
    require(len(perm) == len(val) and {r['id'] for r in perm} == {r['donor'] for r in perm} == val, 'shuffle')
    for r in perm:
        require(all(pairs[r['id']][k] != pairs[r['donor']][k] for k in ('graph', 'pocket_sha256')), 'donor')
    sample = list(rows('physical_200.csv'))
    require(len({r['graph'] for r in sample}) == len(sample) == 200, 'test C parents')
    require(all(r['id'] in val and pairs[r['id']]['graph'] == r['graph'] for r in sample), 'test C membership')
    for name, col in [('valid', 'valid'), ('intra', 'intra_clash'), ('protein', 'protein_clash'), ('atoms_added', 'attached')]:
        require(sum(int(r[col]) for r in sample) == result['physical'][name], name)
    with ZipFile(RUN / 'cases.zip') as archive:
        cases = list(rows('cases/index.csv'))
        require(len(cases) == 10 and archive.testzip() is None, 'cases')
        for r in cases:
            for tag in ('prediction', 'reference'):
                name = 'cases/{}_{}.sdf'.format(r['id'], tag)
                require(archive.read(name) == (RUN / name).read_bytes(), name)
    stage = ROOT / 'runs/v6_1a_geom_and_e2e'
    for line in (stage / 'ARTIFACTS.sha256').read_text().splitlines():
        expected, name = line.split('  ', 1)
        require(digest(stage / name) == expected, name)
    require(digest(ROOT / 'sigmadesign6/chemistry.py') == load(stage / 'VERIFICATION.json')['chemistry_sha256'], 'chemistry v2')
    trajectories = load(stage / 'E2E_TRAJECTORIES.json')['trajectories']
    samples = {(r['id'], r['seed']) for r in trajectories}
    require(len(samples) == len(trajectories) == 147, 'official trajectories')
    for panel, name, count in [('unlocked', '7_UNLOCKED', 21), ('subset', 'BARE_SUBSET', 126)]:
        part = [r for r in trajectories if r['panel'] == panel]
        total = load(stage / ('E2E_OFFICIAL_' + name + '.json'))['total']
        require(len(part) == total['n'] == count, panel)
        for mode in ('raw', 'gated'):
            passed = [r for r in part if r[mode]['e2e_success']]
            require(len(passed) == total[mode]['e2e_success'], mode)
            require(len({r['id'] for r in passed}) == total[mode]['pass3'], mode)
    print('OK: v6-1a, 147 trajectories, paired raw/gated scores and case checksums.')
    union = ROOT / 'runs/v6_2a_bare_port_union'
    for line in (union / 'ARTIFACTS.sha256').read_text().splitlines():
        expected, name = line.split('  ', 1)
        require(digest(union / name) == expected, name)
    bank = load(union / 'BANK_AUDIT.json')
    require(bank['static_gate'] and bank['chemistry_gate'] and not bank['new_clashes'], 'bank gate')
    require(digest(ROOT / 'sigmadesign6/bare_bank.py') == bank['inputs']['bare_bank.py'], 'bank source')
    for name, expected in bank['files'].items():
        require(digest(union / name) == expected, name)
    current = load(union / 'E2E_TRAJECTORIES.json')['trajectories']
    require([(r['id'], r['seed']) for r in current] ==
            [(r['id'], r['seed']) for r in trajectories], 'v6-2a pairing')
    paired = load(union / 'PAIRED_COMPARE_V6_1A_VS_V6_2A.json')['groups']
    for group in paired.values():
        for label, data in [('v6_1a', trajectories), ('v6_2a', current)]:
            part = [r for r in data if r['id'] in group['ids']]
            require(len(part) == group['trajectories'] == 3 * group['complexes'], 'denominator')
            for mode in ('raw', 'gated'):
                hits = [r for r in part if r[mode]['e2e_success']]
                require(len(hits) == group[label][mode]['success'], label)
                require(len({r['id'] for r in hits}) == group[label][mode]['pass3'], mode)
    print('OK: v6-2a, bare bank, 147 paired trajectories and raw/gated subgroups.')
    print(f'OK: {len(manifest)} files, {n} training steps, {len(val)} validation pairs, 200 parents, 10 SDF pairs.')


if __name__ == '__main__':
    main()
