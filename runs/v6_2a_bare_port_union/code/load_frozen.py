"""Load exactly the v6-1a observations. This module has no access to reference assignments."""
from panels import *
from sigmadesign6.bare_bank import BareBank
import assembly
OLD=path('OLD')
def init(which):
    doc=read(R/'BANK_AUDIT.json')
    assert doc['static_gate'] and doc['chemistry_gate']
    assert sha(tmp/'sampler_inputs.json')==doc['input_manifest']
    assert sha(D/'sigmadesign6/bare_bank.py')==doc['inputs']['bare_bank.py']
    manifest=read(tmp/'sampler_inputs.json')
    assembly.setup_archive()
    import probe as z
    assembly.z=z
    configure()
    z.activate(assembly.BASELINE)
    z.setup('cpu',False)
    assert z.proto['seeds']==SEEDS and not z.proto['training']
    if which=='union':
        selected=BareBank.load(R)
    else:
        assert which=='control'
        source=tmp/'control/layout.pt'
        assert sha(source)==doc['control_sha256']
        selected=BareBank(**z.saved(source))
    z.c.m2=selected.layouts()
    z.c.refs=selected.refs
    z.c.archive=tmp/'official'
    z.select_bank(assembly.BASELINE)
    z.rows.clear()
    for key,row in manifest.items():
        i=int(key)
        assert sha(z.c.archive/'inputs'/f'{i}.pt')==row['input_sha']
        z.rows[i]=row
    assert len(manifest)==49
    return list(z.rows)
