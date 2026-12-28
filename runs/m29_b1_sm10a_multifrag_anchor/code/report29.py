"""Rebuild matched development comparisons from immutable per-slot journals."""
from post import *
from collections import Counter
import io
import numpy as np
ENERGY=['Score','Min','Dock']
FAIL=['bad_direction','escaped','short','long','disconnected','hard_overlaps','absolute_intra_clash','absolute_protein_clash']
def dump(name,rows):
    buf=io.StringIO()
    check(len(rows)>0,'empty table')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    write(name+'.csv',buf.getvalue())

def number(v):
    if v in (None,''):return None
    return round(float(v),6) if np.isfinite(float(v)) else None

def measured(x,f,boxes,tests):
    x.update(pb_evaluable=int(bool(f)),pb_pass=None,joint=0)
    if not f:
        check(not x['success'],'successful slot missing structure')
        return x
    h=x['pocket']
    fixed(TMP/f['path'],f['sha256'])
    d=TMP/'energy'/digest([h,f['sha256']])
    pb=read(d/'pb.json')
    sc=read(d/'result.json')
    for file,s in sc['hashes'].items():fixed(d/file,s)
    fixed(d/'raw.sdf',pb['sdf'])
    check(pb['source']==f['sha256'] and list(pb['tests'])==tests and len(tests)==22 and
        pb['passed']==all(pb['tests'].values()) and pb['receptor']==boxes[h]['protein'] and
        sc['hashes']['receptor.pdbqt']==boxes[h]['pdbqt'] and sc['hashes']['mol.sdf']==pb['ligand'],'score join')
    x.update(world_sha=f['sha256'],pb_pass=pb['passed'],joint=int(x['success'] and pb['passed']),
            score_status=sc['score_status'],dock_status=sc['dock_status'],**pb['tests'])
    for k in ENERGY:x[k]=number(sc[k])
    return x

def paired(title,a,b,metrics,plan):
    check(len(a)==len(b) and all((x['pocket'],x.get('seed'))==(y['pocket'],y.get('seed')) for x,y in zip(a,b)),'pairs')
    pockets=sorted(set(x['pocket'] for x in a))
    ids=np.array([pockets.index(x['pocket']) for x in a])
    check(len(pockets)==30 and (np.bincount(ids)==len(a)//30).all(),'blocks')
    n=plan['repetitions']
    draws=np.random.default_rng(plan['seed']).integers(0,len(pockets),size=(n,len(pockets)))
    for k in metrics:
        def get(x):
            if k=='conditional':return x['pb_pass'] if x['success'] else None
            if k in ENERGY+['internal_steric_clash'] and not x['success']:return None
            return x.get(k)
        x,y=[np.array([get(z) for z in table],dtype=float) for table in (a,b)]
        unit=1 if k in ENERGY else 100
        if k=='conditional':mx,my=np.isfinite(x),np.isfinite(y)
        else:mx=my=np.isfinite(x)&np.isfinite(y)
        def estimate(vals,mask):
            s=np.bincount(ids,weights=np.where(mask,vals,0))
            c=np.bincount(ids,weights=mask.astype(float))
            with np.errstate(invalid='ignore',divide='ignore'):
                return unit*s.sum()/c.sum(),unit*s[draws].sum(1)/c[draws].sum(1)
        before,u=estimate(x,mx)
        after,v=estimate(y,my)
        dif=v-u
        dif=dif[np.isfinite(dif)]
        lo,hi=np.quantile(dif,[.025,.975]) if len(dif) else (None,None)
        if k=='joint':check(len(dif)==n,'paired coverage')
        yield dict(comparison=title,metric=k,units='pp' if unit==100 else 'kcal/mol',before=number(before),
            after=number(after),delta=number(after-before),lo=number(lo),hi=number(hi),n0=int(mx.sum()),n1=int(my.sum()),
            draws=len(dif),seed=plan['seed'],increased_count=int((y>x).sum()),decreased_count=int((y<x).sum()))

def mean(a,key):
    q=[float(x[key]) for x in a if x.get(key)!=None]
    return number(np.mean(q)) if q else None
def summary(name,a):
    passed=[x for x in a if x['success']]
    n=len(a)
    joint=sum(x['joint'] for x in a)
    row=dict(name=name,n=n,success=len(passed),joint=joint,joint_pct=number(100*joint/n) if n else None,
             conditional_pct=number(100*joint/len(passed)) if passed else None,
             pb_evaluable=sum(x['pb_evaluable'] for x in a),pb_pass=sum(x['pb_pass'] or 0 for x in a))
    for k in FAIL:
        if any(k in x for x in a):row[k]=sum(x[k] for x in a)
    row['internal_clash_fail_all_evaluable']=sum(x.get('internal_steric_clash')==0 for x in a)
    row['internal_clash_fail_success']=sum(x.get('internal_steric_clash')==0 for x in passed)
    for k in ENERGY:
        for label,sub in [('all',a),('success',passed)]:
            row[k+'_'+label+'_n']=sum(x.get(k)!=None for x in sub)
            row[k+'_'+label+'_mean']=mean(sub,k)
    return row

def generation(plan,boxes,tests,ci,summ):
    import panels
    rows=[]
    baseline=list(csv.DictReader((M28/'task1b/SLOTS.csv').open()))
    for inputs in panels.load_panels():
        panel=inputs[0]['panel']
        base={int(r['slot']):r for r in baseline if r['arm']=='0' and r['panel']==panel}
        check(len(base)==len(inputs)==90 and {r['slot'] for r in inputs}==set(base),'slots')
        old=[]
        for r in inputs:
            ref=base[r['slot']]
            check((ref['pocket'],int(ref['seed']),int(ref['k']))==(r['pocket'],r['seed'],len(r['bag'])),'m28 identity')
            b=dict(pocket=r['pocket'],seed=r['seed'])
            for k in ['success','pb_evaluable','pb_pass','joint','internal_steric_clash',*FAIL]:
                b[k]=int(ref[k]) if ref[k] else None
            for k in ENERGY:b[k]=number(ref[k])
            old.append(b)
        t=summary(panel+'_M25',old)
        check((t['success'],t['joint'])==(plan[panel]['baseline_success'],plan[panel]['baseline_joint']),'M25 tally')
        summ.append(t)
        for arm in (['0'] if panel=='D1' else ['0','soft']):
            name=panel+('_B1' if arm=='0' else '_soft')
            new=[]
            for r in inputs:
                f=TMP/'gen'/panel/str(r['slot'])/arm/'summary.json'
                doc=read(f)
                row=doc['row']
                out=row['output']
                if arm=='0':
                    check(row['initial']==base[r['slot']]['initial'] and row['bag']==r['bag'],'matched start')
                elif 'paired_start' in doc:
                    check(doc['paired_start']==base[r['slot']]['initial'] and len(doc['anchors']) in (3,4)
                          and doc['release']==.25 and row['bag']==r['bag'],'soft control')
                else:check(doc.get('status') in ['no_feasible_core','no_core_pose'] and not out['success'],'unpaired soft')
                x=dict(panel=panel,arm=name,slot=r['slot'],pocket=r['pocket'],seed=r['seed'],k=len(r['bag']),
                       initial=row.get('initial'),paired_start=doc.get('paired_start'),success=int(out['success']),
                       failure='|'.join(out['failure']),status=out.get('status',doc.get('status')),selected=row.get('selected'))
                for k in FAIL:x[k]=int(k in out['failure'])
                new.append(measured(x,row['files'].get('full'),boxes,tests))
            rows.extend(new)
            summ.append(summary(name,new))
            metrics=['success','joint','conditional',*FAIL,'internal_steric_clash',*ENERGY]
            if arm=='0':
                ctrl=new
                ci.extend(paired(panel+'_B1_minus_M25',old,ctrl,metrics,plan['paired']))
            else:ci.extend(paired('D2_soft_minus_B1',ctrl,new,metrics,plan['paired']))
    check(len(rows)==270,'generation incomplete')
    dump('SLOTS_B1',rows)
    return rows

def growing(boxes,tests,summ):
    rows=[]
    for tag in ['CD','crystal']:
        group=[]
        for i in range(30):
            doc=read(TMP/'growing'/tag/str(i)/'summary.json')
            check(doc['i']==i and doc['eligible']==(doc['k']>=4),'growing identity')
            x=dict(panel=tag,**{k:doc[k] for k in ('i','pdb','lig_pdb','pocket','k','provenance','eligible')})
            rows.append(x)
            if not doc['eligible']:continue
            check(len(set(doc['anchors']))==2,'growing anchor count')
            x.update({k:doc[k] for k in ('full_rmsd','rmsd','max_bond','max_tip','cos')})
            g=doc['geometry']
            x.update(anchors='|'.join(map(str,doc['anchors'])),protein=g['protein'],intra=g['intra'],
                bad_angles=g['cross_angles_lt85'],free_hit=int(doc['rmsd']<2),hit=int(doc['full_rmsd']<2))
            x['success']=0
            measured(x,doc['ref'],boxes,tests)
            x['success']=int(not(g['protein'] or g['intra'] or g['cross_angles_lt85']) and
                x['bond_angles'] and x['bond_lengths'] and x['internal_steric_clash'])
            x['joint']=int(x['pb_pass'] and x['success'])
            group.append(x)
        if tag=='crystal':check(len(group)==30,'independent crystals')
        out=summary('Growth_'+tag,group)
        out.update({k:mean(group,k) for k in ('rmsd','full_rmsd','max_bond','max_tip','cos')})
        out.update(hit=sum(x['hit'] for x in group),free_hit=sum(x['free_hit'] for x in group))
        summ.append(out)
    dump('GROWING_B1',rows)
    return rows

def docking(plan,ci,summ):
    ids=read(M28/'task1a/PROTOCOL.json')['ids']
    raw=read(TMP/'redock.json')
    base=[r for r in csv.DictReader((M28/'task1a/PB308_M25_10A_PER_COMPLEX.csv').open()) if r['model']=='M2.5_M2.6_Unified']
    check(len(raw)==1200 and len(ids)==30 and len(base)==600,'N=20')
    old={(r['id'],int(r['seed'])):r for r in base}
    picks={}
    for tag in ['M25','B1','U1_protein']:
        panel=[]
        for h in ids:
            if tag=='M25':
                selected,=[r for r in base if r['id']==h and 'Vinardo-PB5' in r['selection'].split('|')]
                oracle=max(int(old[h,s]['joint']) for s in range(20))
                q=dict(seed=int(selected['seed']),rmsd=float(selected['rmsd_A']),joint=int(selected['joint']),
                    vinardo=float(selected['vinardo']),pb5=float(selected['pb5']))
            else:
                rows=sorted([r for r in raw if r['id']==h and r['model']==tag],key=lambda x:x['seed'])
                check([r['seed'] for r in rows]==list(range(20)) and len({r['prior'] for r in rows})==20,'seed coverage')
                for r in rows:
                    if tag=='B1':check(r['prior']==old[h,r['seed']]['prior_sha256'],'10A prior')
                    fixed(TMP/'G2/40'/tag/h/str(r['seed'])/'pred.sdf',r['pred'])
                    check(r['rank']==-r['vinardo']*r['pb5']**4 and r['joint']==int(r['rmsd']<2 and r['valid']),'ranking')
                q=max(rows,key=lambda x:x['rank'])
                oracle=max(r['joint'] for r in rows)
            panel.append(dict(model=tag,pocket=h,oracle=oracle,**{k:q[k] for k in ('seed','rmsd','joint','vinardo','pb5')}))
        picks[tag]=panel
        summ.append(dict(name='PB30_'+tag,n=30,joint=sum(r['joint'] for r in panel),oracle=sum(r['oracle'] for r in panel),
                    joint_pct=number(100*mean(panel,'joint')),rmsd=mean(panel,'rmsd')))
    check((sum(r['joint'] for r in picks['M25']),sum(r['oracle'] for r in picks['M25']))==(17,21),'m28 docking')
    for tag in ['M25','U1_protein']:
        a,b=[[dict(r,seed=None) for r in picks[t]] for t in [tag,'B1']]
        ci.extend(paired('PB30_B1_minus_'+tag,a,b,['joint','oracle'],plan['paired']))
    dump('PB30_B1',[x for z in picks.values() for x in z])
    return raw

def decide(t,ci,plan):
    d2,=[r for r in ci if r['comparison']=='D2_B1_minus_M25' and r['metric']=='joint']
    checks=dict(D1_joint=t['D1_B1']['joint']>=plan['D1']['min_joint'],
        D2_joint=t['D2_B1']['joint']>=plan['D2']['min_joint'],D2_paired=d2['lo']>0,
        PB30=t['PB30_B1']['joint']>=plan['crystal_docking']['min_joint'])
    return ('Go' if all(checks.values()) else 'No-Go'),checks

def report(d,curve,t,ci,decision,checks,split,g,mem,growth):
    def pct(x):return '无可用样本' if x==None else f'{x:.1f}%'
    def val(x):return '缺失' if x==None else f'{x:.3f}'
    def interval(label):
        z,=[r for r in ci if r['comparison']==label and r['metric']=='joint']
        return f"{z['delta']:+.1f} 个百分点，95% 区间 [{z['lo']:+.1f}, {z['hi']:+.1f}]"
    fail='、'.join(k for k,v in checks.items() if not v)
    v=t['D2_B1']
    p=t['PB30_B1']
    a=t['D1_B1']
    reason='未达标项为 '+fail+'。' if fail else '四项硬门槛均达到，可进入下一轮封箱审批。'
    lines=['# B-1 小分子 10 Å 统一训练与开发集验收','',
        f"**{decision}**。{reason}Official CrossDocked 100 保持封存，本轮未执行全量 PB308。",
        f"第 {d['step']} 步 EMA 在 D1 端到端通过 {a['joint']}/90，条件通过率 {pct(a['conditional_pct'])}。D2 端到端通过 {v['joint']}/90，相对 M2.5 变化 {interval('D2_B1_minus_M25')}。PB308-30 命中且合规 {p['joint']}/30。",
        '', '## 数据与历史暴露','',
        f"本机 PDBBind v2020 和 CrossDocked 训练划分共同提供 {split['full_n']:,} 个完整配体样本，另有 {split['bare_n']:,} 个裸核训练条目。仅接收已有封存审计能够覆盖的 PDB 编号。未下载外部数据。",
        '', '| 来源 | 1–3 | 4–6 | 7–10 | 11+ |','|---|---:|---:|---:|---:|']
    for k,r in split['full_pool'].items():lines.append('| '+k+' | '+' | '.join(str(x) for x in r.values())+' |')
    lines.extend(['',
        '本次新增训练样本相对留出集及 PB428 的 PDB4、口袋哈希和 InChIKey 前 14 位交集均为 0。Official 100 使用父级审计、训练子集证书及 96 条连接性排除键，未读取其原始文件进行独立重算。访问钩子通过 6 个拦截测试。',
        'U1 历史训练名单与 PB428 有 23 个配体连接性键重合。计入受体和配体来源后，与原 val_select、test_dev 分别有 2,245、46 个 PDB 编号重合。本轮清洗不能消除起点权重中可能已有的信息。独立晶体 30 例及 VAL_FULL_K7 的三个标识均与 U1 原训练名单无交集。','',
        '## 训练与选模','',
        '首轮全解冻检出 72 个零梯度张量，按结构复核后保留原权重并冻结。40 个属于关闭的片段间分支，30 个对应未读取的力输出目标，其余 2 个不参与一阶向量输出。三卡分别确认其余 1,120 个张量梯度非零。Step-0 差异为 0，混合锚点与全自由模式的 SE(3) 误差均小于 1e-4。',
        f"更换到物理 GPU 2、6、7 后重跑 Gate-0，沿用第 0 步起点。BF16 的最大相对损失误差为 {100*max(x['loss_rel'] for x in g['autocast']):.2f}%，高于 5% 门槛，训练采用 TF32。三个含注意力的离散头使用 SDPA，deco 为 MLP。每步 24 pose 加 24 aux，共 6,000 步，每类 144,000 个样本。k=10 每卡 8 例的峰值保留显存为 {max(x['reserved'] for x in g['stress'][-1]['memory']):.2f} GiB，低于 45 GiB 目标。训练抽查记录最低空闲 {mem:.2f} GiB。",
        '每 1,000 步以三卡确定性 FP32 分片验证。V1 的 128 例 pose 损失和 32 例轨迹 RMSD 均须不超过 U1 的 1.05 倍。候选按 V2 中位 RMSD 与 V3 自由片段平均 RMSD 的等权均值升序排列，同分选更早的步数。V2 的 32 例中两档各 16 例。V3 在同批样本上固定连通子集。',
        '', '| 步数 | V1 pose | 轨迹 Å | V2 <2 Å | V2 中位 Å | V2 最大键长误差均值 Å | V2 方向余弦 | V3 自由 RMSD Å | V3 最大键长误差均值 Å | 入围 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
    for r in curve:
        u,v,w=r['V1'],r['V2'],r['V3']
        ok='基线' if not r['step'] else '是' if r['eligible'] else '否'
        lines.append(f"| {r['step']} | {u['pose']:.4f} | {u['trajectory']:.4f} | {pct(v['success_pct'])} | {v['median']:.3f} | {v['max_bond']:.3f} | {v['cos']:.3f} | {w['rmsd']:.3f} | {w['max_bond']:.3f} | {ok} |")
    lines.extend(['','## 从头生成与软锚定','',
        'D1 直接使用原始间隔为 4 的 90 个槽位号，D2 使用连续的 90 个槽位号。运行中修复了失败样本目录与 D1 非连续编号的处理，已有结果从断点恢复，所有编号均与 m28 核对。复用 m28 的袋、种子、Base_A3 与 D2 装饰器。端到端要求生成成功且 PoseBusters 0.6.5 dock 的 22 项均通过。内碰撞列统计全部可评估分子中的失败数。能量为成功且有对应测量的子集均值，单位 kcal/mol。各列可用分母见 SUMMARY_B1.csv。','',
        '| 组别 | 成功 | 端到端 | 条件 PB | 方向失败 | 逃逸 | 内碰撞 | Vina Score | Min | Dock |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for name in ['D1_M25','D1_B1','D2_M25','D2_B1','D2_soft']:
        r=t[name]
        lines.append(f"| {name} | {r['success']}/90 | {r['joint']}/90 | {pct(r['conditional_pct'])} | {r['bad_direction']} | {r['escaped']} | {r['internal_clash_fail_all_evaluable']} | {val(r['Score_success_mean'])} | {val(r['Min_success_mean'])} | {val(r['Dock_success_mean'])} |")
    lines.extend(['',
        f"D1 相对 M2.5 的端到端变化为 {interval('D1_B1_minus_M25')}。D2 软锚定先从给定片段袋生成 3–4 块核心，在 t=0.25 释放核心联合精修，相对同袋纯联合扩散变化为 {interval('D2_soft_minus_B1')}。探索组未参与选模和门控。",
        '按 30 个口袋配对重采样，每袋保留 3 个种子，重复 2,000 次，随机种子 642011。区间取 2.5% 和 97.5% 分位数。条件 PB 分母按各组成功数计算。能量和单项 PB 的配对差仅统计双方均成功且有可用值的样本。',
        '', '## 晶体对接','',
        '| 模型 | 口袋 | Vinardo-PB5 | Oracle 联合命中 |','|---|---:|---:|---:|',
        '| SigmaDock 原版 | 5 Å | 19/30 | 20/30 |'])
    for name in ['M25','U1_protein','B1']:
        row=t['PB30_'+name]
        lines.append(f"| {name} | 10 Å | {row['joint']}/30 | {row['oracle']}/30 |")
    lines.extend(['',
        '首次按单例运行种子 0 时，首批 10 个先验中有 4 个哈希不匹配。评分前已隔离这 10 个单例结果。按原分组仅保留面板内样本后重新合批，最终 B-1 共 600 个起点逐个核对 m28 哈希。此修复未变更权重、选模或门槛。',
        '复用 m28 G2 面板与每例 20 个先验种子。主排序按负 Vinardo 能量乘 PB5 的四次方，平分优先较小种子。联合命中要求 RMSD 小于 2 Å 且满足 redock 合规检查。Oracle 只参与事后统计。U1_protein 使用蛋白中心。B-1 同时更改了训练池和损失，两组差异不能单独归因于中心抖动。',
        '', '## Fragment Growing','',
        '独立晶体中 4 个受体的 Meeko 初次处理失败。复核硫原子间距后，沿用 m28 的 CYX 模板处理唯一匹配的二硫键，30 个受体全部保留。原始链号与模板、受体哈希见 CRYSTAL_RECEPTORS.json。',
        '每例固定两个连通片段。test_dev 保留 30 条来源记录，只评估 k≥4 的条目。docked/min 是对接或最小化后的坐标。独立 PDBBind 组使用晶体核心。几何通过要求没有 1.50 Å 内的蛋白碰撞、1.60 Å 内的非键碰撞和小于 85° 的切口相关角，且通过 PB 键长、键角与内部碰撞检查。完整 PB 单独计数。恢复使用固定参考系原子对应 RMSD。',
        '', '| 数据源 | 符合条件 | 几何通过 | 22 项 PB | 自由 RMSD Å | 自由 <2 Å | 整体 <2 Å | Vina Score |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for tag in ['CD','crystal']:
        x=t['Growth_'+tag]
        lines.append(f"| {tag} | {x['n']}/30 | {x['success']} | {x['pb_pass']} | {val(x['rmsd'])} | {x['free_hit']} | {x['hit']} | {val(x['Score_all_mean'])} |")
    source=Counter(r['provenance'] for r in growth if r['eligible'] and r['panel']=='CD')
    lines.extend(['','test_dev 合格样本的来源分布为 '+('、'.join(f'{k} {v} 例' for k,v in sorted(source.items())) or '空')+'。',
        '', '## 判定规则与产物','',
        '硬门槛为 D1 至少 63/90，D2 至少 32/90 且相对 M2.5 的端到端差值区间下界大于 0，PB308-30 至少 19/30。D1 条件 PB 90% 和 D2 36/90 为提升目标。FINAL_CHECKS.json 的 passed 表示执行与完整性检查通过。是否建议下一轮封箱由 decision 字段给出。',
        '',f"锁定 EMA 的 SHA256 为 `{d['sha256']}`。四头损失与完整验证指标见 VALIDATION.json。原始结构、断点和每例评分保留在本机 .work/。",''])
    write('REPORT_B1_SM10A_ZH.md','\n'.join(lines))

def final():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU report')
    d=locked()
    verify()
    for file,h in read('BLIND_CODE_LOCK.json').items():fixed(Path(file),h)
    curve=read('VALIDATION.json')
    split=read('SPLIT_AUDIT.json')
    gate=read('GATE0.json')
    cfg=read('CONFIG.json')
    check(all(not any(row.values()) for row in split['overlap'].values()) and not split['official_access']
          and boundary_tests()==split['Official100_hook']==6,'boundary')
    check(len(gate['workers'])==3 and len(cfg['frozen'])==72 and cfg['n']==8 and not cfg['bf16'],'config')
    for w in gate['workers']:
        check(w['step0']==0 and w['grad_tensors']==1120 and not w['zero'] and w['dummy_max']<1e-4 and
            len(w['se3'])==6 and all(max(x['force'],x['scalar'])<1e-4 for x in w['se3']),'gate')
    stamps={}
    for stage in ['','crystal_','develop_']:
        stamps[stage or 'train']=[]
        for i,(j,u) in enumerate(UUID.items()):
            rec=read(TMP/f'{stage}device{i}.json')
            check((rec['rank'],rec['physical'],rec['uuid'])==(i,j,u),'runtime assignment')
            if stage:check(rec['ema']==d['sha256'] and rec['fp32'],'blind provenance')
            stamps[stage or 'train'].append(u)
    for v in curve:
        check(v['world']==3 and v['V2']['n']==v['V3']['n']==32,'validation coverage')
        if v['step']:fixed(TMP/v['file'],v['sha256'])
        for k in ['V2','V3']:
            rows=read(TMP/f"{k}_{v['step']}.json")
            check([x['i'] for x in rows]==list(range(32)),'validation shard')
            check(all((1<=x['anchor']<x['k']) if k=='V3' else x['anchor']==0 for x in rows),'validation anchor')
    mem=[read(TMP/f'memory{i}.json') for i in range(3)]
    check(all(m['step']==6000 and m['free']>=12 for m in mem),'terminal memory')
    train=[json.loads(line) for line in (R/'logs/train267.log').read_text().splitlines() if line.startswith('{"stage": "TRAIN"')]
    check(any(x['step']==6000 for x in train),'terminal train step')
    free=min([m['free'] for m in mem]+[x['memory']['free'] for x in train])
    plan=read('ACCEPTANCE_PLAN.json')
    boxes=read(TMP/'score_boxes.json')
    for rec in read('CRYSTAL_RECEPTORS.json')['rows']:
        check(boxes[rec['pocket']]['pdbqt']==rec['receptor'],'crystal receptor drift')
    tests=read(M28/'task1b/SCORING_PROTOCOL.json')['tests']
    ci=[]
    summ=[]
    rows=generation(plan,boxes,tests,ci,summ)
    growth=growing(boxes,tests,summ)
    raw=docking(plan,ci,summ)
    dump('SUMMARY_B1',summ)
    dump('PAIRED_CI',ci)
    t={q['name']:q for q in summ}
    decision,checks=decide(t,ci,plan)
    report(d,curve,t,ci,decision,checks,split,gate,free,growth)
    write('FINAL_CHECKS.json',dict(passed=True,decision=decision,requirements=checks,
        official_access=False,official_unsealed=False,official_evidence=split['official_proof'],
        inherited_U1=split['original_U1_overlap'],runtime=stamps,step=d['step'],ema=d['sha256'],
        steps=6000,selection_sha=sha(R/'DECISION_LOCK.json'),validation_steps=[r['step'] for r in curve],
        growth_eligible=sum(x['eligible'] for x in growth),cd_slots=len(rows),pb_checks=tests,redocking=len(raw),
        redocking_sha256=sha(TMP/'redock.json'),minimum_recorded_free_GiB=free,baseline_sha=plan['baseline_sha']))
    names=['.gitignore','REPORT_B1_SM10A_ZH.md','SUMMARY_B1.csv','PAIRED_CI.csv','PB30_B1.csv','SLOTS_B1.csv',
           'GROWING_B1.csv','START267.sha256','ACCEPTANCE.sha256','BLIND_START.sha256']
    names += [k+'.json' for k in ('ACCEPTANCE_PLAN ARCHIVES BARE_AUDIT BLIND_CODE_LOCK CANONICAL CODE_LOCK CONFIG '
        'DATA_INVENTORY DECISION_LOCK FINAL_CHECKS FULL_THAW_AUDIT FULL_THAW_CODE_LOCK GATE0 GATE0_FULL_THAW '
        'INPUT_LOCK PB_POCKET_AUDIT RECHECK SPLIT_AUDIT VALIDATION').split()]
    if (R/'SEED0_AUDIT.json').exists():names.append('SEED0_AUDIT.json')
    names+=['CRYSTAL_RECEPTORS.json','SLOTS_AUDIT.json']
    allowed=set(read('CODE_LOCK.json'))|set(read('BLIND_CODE_LOCK.json'))
    names+=sorted(str(Path(p).relative_to(R)) for p in allowed if Path(p).parent==R/'code')
    for f in names:
        p=R/f
        check(p.is_file() and p.resolve()==p and p.stat().st_size<1000000,'manifest path or size '+f)
    write('ARTIFACTS.sha256',''.join(f'{sha(R/f)}  {f}\n' for f in sorted(names)))
    status('ACCEPTANCE_CHECKS_PASSED',decision=decision,checks=checks)

if __name__=='__main__':final()
