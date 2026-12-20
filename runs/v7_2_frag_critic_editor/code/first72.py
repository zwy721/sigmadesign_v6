from guard72 import *
def main():
    if (R/'DONE_1a.json').is_file():return
    with exclusive():
        state('0' if not (R/'DONE_0.json').exists() else '1','启动物理 GPU 4 作业，CUDA 初始化前先核验输入和划分')
        check_inputs();rs=split()
        cfg=dict(version='v7-2',gpu=4,uuid=UUID,max_used_exclusive_MiB=500,other_cards=False,FP32=True,TF32=False,AMP=False,benchmark=False,deterministic=True,seed=72000,
            task='FragmentCriticEditor',D=256,H=8,layers=3,dropout=.15,encoder='frozen EqV2',chem=270,geom=12,classes=2183,
            time=[.005,.06],samples=[.35,.35,.30],SA_gap=1.,logp_gap=1.5,chem_attempts_per_site=24,
            steps=16000,real_start=10001,train_pockets_for_mining=500,real_fraction=.15,batch=16,warmup=500,clip=1,wd=.01,lr=3e-4,schedule='cosine',optimizer='AdamW',
            critic_weights=[.15,1.,1.],editor_weights=[.25,1.],smoothing=.05,val_size=512,eval_every=2000,
            select='max mean of Macro-F1 and corrupted Top5, earliest tie',fpr=[.1,.25],margin=[.15,0.],risk_drop=.1,
            k=6,main_steps=11,suffix_steps=9,arm='A3_Ref_B90_M',deco='D0',vina=dict(version='1.2.5',seed=642014,minimize=200,exhaustiveness=8),bootstrap=2000)
        if (R/'CONFIG.json').exists():require(read('CONFIG.json')==cfg,'config changed')
        else:write('CONFIG.json',cfg)
        from train72 import Source,encoder,FragmentCriticEditor,gates,train,frozen
        import torch
        src=Source(rs)
        state('0' if not (R/'DONE_0.json').exists() else '1','输入哈希、划分、候选池通过，复检 GPU 4')
        dev=gpu();enc=encoder(dev);frozen(enc)
        torch.manual_seed(72001)
        net=FragmentCriticEditor(src.arr).to(dev)
        if not (R/'DONE_0.json').exists():gates(src,net,enc)
        train(src,enc,net,10000)
if __name__=='__main__':run(main)
