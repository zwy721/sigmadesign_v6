"""Offline integrity and consistency checks for the published v6-2c decoration run."""
import csv
import hashlib
import json
import math
from pathlib import Path

RUN = Path(__file__).resolve().parent
PRIOR = RUN.parent / 'v6_1_decoration'


def check(ok, name):
    if not ok:
        raise ValueError(name)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    return json.loads((RUN / name).read_text(encoding='utf8'))


def rows(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def score(group):
    return (group['pr_auc'] + group['macro_f1']) / 2


def main():
    files = {}
    for line in (RUN / 'ARTIFACTS.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        path = RUN / name
        check(name not in files and RUN in path.resolve().parents and not path.is_symlink(), name)
        check(sha(path) == digest, name)
        files[name] = digest
    changes = load('PUBLICATION.json')['changed']
    for name, pair in changes.items():
        check(files[name] == pair['published_sha256'], name)
    cfg = load('CONFIG.json')
    for name, digest in cfg['code'].items():
        key = 'code/' + name
        check(changes.get(key, {}).get('original_sha256', files[key]) == digest, key)
    result = load('RESULTS.json')
    check(files['best_decoration_v15.pt'] == result['checkpoint_sha256'], 'weight digest')
    check(load('UNIT_TESTS.json')['passed'], 'gates')
    state = load('STATE.json')
    check(state['worker_exit'] == 0 and state['worker_released'], 'final state')
    for key in ('A', 'B', 'C'):
        test = load('TEST_' + key + '.json')
        if key == 'C':
            check(result['C'] == test, key)
        else:
            check(all(result[k] == v for k, v in test.items()), key)
    train_ids = {int(x['id']) for x in rows(PRIOR / 'pairs.csv') if x['split'] == 'train'}
    steps = drops = 0
    with (RUN / 'train.jsonl').open(encoding='utf8') as stream:
        for steps, line in enumerate(stream, 1):
            entry = json.loads(line)
            check(entry['step'] == steps and len(entry['ids']) == len(entry['t']) == 12, steps)
            cd_ids = set(entry['ids'][6:])
            check(len(cd_ids) == 6 and cd_ids <= train_ids and len(entry['drop']) == 6, steps)
            drops += sum(entry['drop'])
            check(all(math.isfinite(entry[k]) for k in ('loss', 'lr', 'grad', 'nll')), steps)
    check(steps == result['steps'] == state['step'] == 40000, 'training length')
    check(drops / (6 * steps) == state['drop_rate'], 'pocket dropout')
    vals = [load(f'val_{n:05d}.json') for n in range(2000, steps + 1, 2000)]
    best = max(vals, key=lambda v: score(v['cd']['unseen']))
    check(best['step'] == result['best_step'] == 34000, 'selection')
    check(score(best['cd']['unseen']) == result['score'] == score(result['A']['unseen']), 'score')
    for source, key in [('cd', 'A'), ('geom', 'A_GEOM')]:
        for group, metric in best[source].items():
            check(metric == result[key][group], (source, group))
    check(result['replay'] == load('REPLAY_CHECK.json') and result['replay']['delta'] == 0, 'replay')
    check(sha(PRIOR / 'shuffle.csv') == result['B']['shuffle_sha256'], 'donors')
    check(result['CFG']['1.0']['metrics'] == result['B']['normal'], 'CFG s=1')
    paired = rows(RUN / 'physical_200.csv')
    reference = rows(PRIOR / 'physical_200.csv')
    check(len({x['parent'] for x in paired}) == len(paired) == 200, 'parent count')
    check([(x['id'], x['parent']) for x in paired] == [(x['id'], x['graph']) for x in reference], 'IDs')
    for mode in ('raw', 'gated'):
        for k in ('valid', 'attached', 'protein_clash', 'intra_clash', 'fallbacks'):
            check(sum(int(x[mode + '_' + k]) for x in paired) == result['C'][mode][k], (mode, k))
    cases = rows(RUN / 'cases/index.csv')
    check(len({x['id'] for x in cases}) == len(cases) == 10, 'SDF pairs')
    for case in cases:
        for tag in ('prediction', 'reference'):
            name = 'cases/' + case[tag]
            check(name in files and (RUN / name).read_bytes().count(b'$$$$') == 1, name)
            check(float(case[tag + '_max_abs_A']) < 0.001, tag)
    print(f'OK. {len(files)} files, {steps} steps, {len(vals)} validations, 200 pairs, 20 SDFs.')


if __name__ == '__main__':
    main()
