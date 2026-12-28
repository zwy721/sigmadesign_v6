from safety import *
old=read(TMP/'precanonical_rows.json')
cur=read(TMP/'rows.json')
check(old['train']==cur['train'] and old['val_select']==cur['val_select'] and old['test_dev']==cur['test_dev'],'bare selection drift')
bare=read(TMP/'bare_keys.json')
fixed(TMP/'bare_keys.json',read('BARE_AUDIT.json')['keys_sha'])
for part in ['growth','val_full']:
    check(not set(bare.values())&{r['inchi14'] for r in cur[part]},'bare vs full leakage')
for part in ['full','growth','val_full']:
    check(all(len(x['cut_order'])==x['k']-1 for x in cur[part]),'inconsistent cuts')
check({x['cache'] for rows in old.values() for x in rows if 'cache' in x}==
      {x['cache'] for rows in cur.values() for x in rows if 'cache' in x},'candidate drift')
check(read('PB_POCKET_AUDIT.json')['passed'],'PB')
pin('RECHECK.json',dict(split=sha(R/'SPLIT_AUDIT.json'),passed=True,
    heldout_ids_unchanged=all([x['cache'] for x in old[k]]==[x['cache'] for x in cur[k]] for k in ('growth','val_full'))))
