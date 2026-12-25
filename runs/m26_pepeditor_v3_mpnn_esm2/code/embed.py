"""Offline frozen receptor representations. Input is a deduplicated list of verified receptor windows."""
import safety as s
from safety import *
from device_m2 import setup,refresh
import torch,numpy as np,fcntl,gc
ESM=W/'esm2_cache'
PIN='a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0'
def log_retry(reason,**detail):
    with (W/'repair.lock').open('a') as z:
        fcntl.flock(z,fcntl.LOCK_EX)
        history=read('RECOVERY.json') if (R/'RECOVERY.json').exists() else []
        history.append(dict(time=datetime.datetime.now().astimezone().isoformat(),reason=reason,**detail))
        write('RECOVERY.json',history)
def language_model(dev):
    from transformers import EsmModel
    src=W/'esm2'
    fixed(src/'model.safetensors',PIN)
    fixed(src/'config.json','539095c22efc52a09d6147074ba4ca119f76a890df5901213b2b55f7d2f96b2b')
    fixed(src/'vocab.txt','0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03')
    voc=(src/'vocab.txt').read_text().splitlines()
    net,info=EsmModel.from_pretrained(str(src),local_files_only=True,add_pooling_layer=False,
                 use_safetensors=True,output_loading_info=True)
    check(net.config.hidden_size==1280 and not info['missing_keys'] and not info['mismatched_keys'],'ESM weights')
    return net.eval().requires_grad_(False).to(dev),{x:i for i,x in enumerate(voc)}
@torch.no_grad()
def embed(dev,seqs):
    ESM.mkdir(exist_ok=True)
    keys=sorted(seqs,key=lambda k:(-len(seqs[k]),k))
    n=len(keys);j=0;cap=128;model=None;files={}
    start=time.monotonic()
    while j<n:
        k=keys[j]
        f=ESM/(k+'.npy')
        if f.exists():
            x=np.load(f,allow_pickle=False)
            check(x.shape==(len(seqs[k]),1280) and x.dtype==np.float16 and np.isfinite(x).all(),'cached features')
            files[k]=sha(f);j+=1;continue
        if model is None:model,vocab=language_model(dev)
        b=max(1,min(cap,4096//(2+len(seqs[k]))))
        batch=keys[j:j+b]
        def compute():
            refresh()
            toks=torch.full((len(batch),len(seqs[k])+2),vocab['<pad>'],dtype=torch.long)
            for i,key in enumerate(batch):
                seq=seqs[key];check(len(seq)<=1022 and hashlib.sha256(seq.encode()).hexdigest()==key,'window hash')
                toks[i,:len(seq)+2]=torch.tensor([vocab['<cls>'],*[vocab[a] for a in seq],vocab['<eos>']])
            mask=(toks!=vocab['<pad>']).long()
            hidden=model(input_ids=toks.to(dev),attention_mask=mask.to(dev)).last_hidden_state.half().cpu().numpy()
            check(np.isfinite(hidden).all(),'nonfinite ESM')
            for i,key in enumerate(batch):
                file=ESM/(key+'.npy')
                tmp=file.with_suffix('.part')
                with open(tmp,'wb') as stream:np.save(stream,hidden[i,1:len(seqs[key])+1],allow_pickle=False)
                tmp.replace(file)
                files[key]=sha(file)
        try:compute()
        except RuntimeError as e:
            if 'out of memory' not in str(e).lower():raise
            cap=max(1,b//2);log_retry('ESM OOM',offset=j,new=cap)
            gc.collect();torch.cuda.empty_cache()
            if b==1:time.sleep(20)
            continue
        j+=len(batch)
        if j%500<len(batch) or j==n:status('ESM',done=j,n=n,seconds=time.monotonic()-start)
    return files
def run():
    s.PHASE='embed'
    test_boundary()
    fixed(INITIAL,HASH0)
    a=read('RECEPTORS.json')
    fixed(W/'sequences.json',a['seq'])
    check(read('SPLIT_AUDIT.json')['passed'],'split')
    dev,card=setup(2)
    start=time.monotonic()
    seqs=read(W/'sequences.json')
    files=embed(dev,seqs)
    pin(W/'esmfiles.json',files)
    info=dict(model='facebook/esm2_t33_650M_UR50D',revision='08e4846e537177426273712802403f7ba8261b6c',weights=PIN,
           dim=1280,device=card,precision='FP32 to FP16 storage',covered=len(files),coverage=len(files)/len(seqs),
           windows=a['windows'],residues=a['residues'],receptor_only=True,cache_sha256=sha(W/'esmfiles.json'),
           seconds=time.monotonic()-start,source=a['policy'],blind='Held-out windows independently computed after decision lock')
    write('ESM2_STATUS.json',info);status('ESM_READY',**info)
if __name__=='__main__':guard(run)
