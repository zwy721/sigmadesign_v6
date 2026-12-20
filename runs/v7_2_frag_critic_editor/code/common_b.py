"""Only the read bindings required by the sealed witness_b solver."""
from base4 import R,read,write,execute,state,Path,os,sha
A=Path(os.environ['A'])
def oldread(p):
    assert p=='VOCAB_AUDIT.json'
    return read(A/p)
