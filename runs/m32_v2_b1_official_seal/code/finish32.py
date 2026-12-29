"""Reconcile both score ledgers with their seals and write a Chinese report."""
from locked import *
import ast,subprocess
def csvrows(file):
    with (R/file).open() as f:return list(csv.DictReader(f))
def pct(x):return 'NA' if x is None else f'{x*100:.2f}%'
def number(x):return 'NA' if x is None else f'{float(x):.3f}'
def archive_match(samples):
    oldfile=M27/'DIAG_PER_COMPLEX.csv'
    fixed(oldfile,'419b1fe44d81519c7c0fff46de596cac61a16e33465a1babb692f4136769efb5')
    old=[r for r in csvrows(oldfile) if r['group']=='G1' and r['experiment']=='B0-2' and r['pool']=='20' and r['model']=='SigmaDock_orig']
    b1=[r for r in csvrows(checked(M29,'PB30_B1.csv')) if r['model']=='B1']
    check(len(old)==600 and len(b1)==30,'archive comparison')
    lookup={(r['id'],r['seed']):r for r in samples if r['model']=='SigmaDock_orig_G1'}
    sel={(r['model'],r['id']):r for r in samples if 'Vinardo-PB5' in r['selected']}
    pairs=[(r,lookup[r['id'],r['seed']]) for r in old]
    zero=[(x,y) for x,y in pairs if x['seed']=='0']
    x=dict(prior_equal=sum(a['prior_sha256']==b['prior'] for a,b in pairs),
        nonzero_sha_equal=sum(a['seed']!='0' and a['output_sha256']==b['pred'] for a,b in pairs),
        zero_sha_equal=sum(a['output_sha256']==b['pred'] for a,b in zero),
        zero_max_rmsd_diff=max(abs(float(a['rmsd_A'])-float(b['rmsd'])) for a,b in zero),
        zero_joint_flips=sum(a['joint']!=b['joint'] for a,b in zero),
        orig_top_joint_flips=sum(a['joint']!=sel['SigmaDock_orig_G1',a['id']]['joint'] for a in old if 'Vinardo-PB5' in a['selection']),
        B1_top_joint_flips=sum(a['joint']!=sel['B-1_G2',a['pocket']]['joint'] for a in b1),
        B1_selected_seed_changes=sum(a['seed']!=sel['B-1_G2',a['pocket']]['seed'] for a in b1))
    check(x['prior_equal']==600,'prior')
    write('PB30_REPLAY_AUDIT.json',x)
    return x
def main():
    gate=read('VERIFY.json')
    lock=sealed()
    check(lock['checkpoint']==MODEL_SHA and read(checked(M29,'DECISION_LOCK.json'))['sha256']==MODEL_SHA,'EMA')
    fixed(MODEL,MODEL_SHA)
    check(gate['passed'] and gate['max_se3']<1.e-4 and lock['max_writeback_A']<1.e-12,'geometry')
    for f,k in [('GENERATION_LOCK_CD100.json','cd_sha'),('GENERATION_LOCK_PB308.json','pb_sha'),
                ('CASE_INDEX.json','cases_sha'),('DEVICES.json','devices_sha')]:fixed(R/f,lock[k])
    cd=read('GENERATION_LOCK_CD100.json')
    check(all(cd[k]==lock[k] for k in cd) and len(set((r['arm'],r['slot']) for r in cd['slots']))==4000,'generation')
    for rec,doc in rows(lock):
        for x in doc['results'].values():
            for f in x['files'].values():
                fixed(TMP/f['path'],f['sha256'])
                check(f['writeback_A']<1e-12,'world')
    cases=read('CASE_INDEX.json')['cases']
    check(len(cases)==3,'casepack')
    for c in cases:fixed(R/c['file'],c['sha256'])
    cfg=read('CONFIG.json')
    check(all(cfg[k]==0 for k in ['training','tuning','selection']),'single weight')
    growthfile=checked(M29,'GROWING_B1.csv')
    growth=csvrows(growthfile)
    growing={}
    for name,n in [('CD',15),('crystal',30)]:
        selected=[r for r in growth if r['eligible']=='True' and r['panel']==name]
        check(len(selected)==n,'growth eligibility')
        growing[name]=dict(n=n,passed=sum(int(r['pb_pass']) for r in selected))
    pb=read('GENERATION_LOCK_PB308.json')
    for f,h in pb['code'].items():fixed(R/'code'/f,h)
    q=read('PB_PROTOCOL.json')
    pb_audit=read('PB_SCORE_AUDIT.json')
    fixed(TMP/'pb/redock.json',pb_audit['scores_sha'])
    fixed(TMP/'pb/receptors.json',pb_audit['pdbqt_sha'])
    check(pb_audit['seal']==lock['pb_sha'] and pb_audit['rows']==12280 and pb_audit['binaries']==q['binaries'],'PB scoring')
    compatibility=read('PB_VINARDO_COMPAT.json')
    check(compatibility['unchanged']==303 and compatibility['original_errors']==160,'Vinardo exceptions')
    for k,r in compatibility['affected'].items():
        fixed(TMP/'pb/pdbqt'/k/'receptor.pdbqt',r['before'])
        fixed(TMP/'pb/parser'/(k+'_supported.pdbqt'),r['after'])
    if (R/'VINA_PREP_INCIDENT.json').exists():fixed(TMP/'stop_meeko.json',read('VINA_PREP_INCIDENT.json')['stop'])
    released=read(TMP/'released.json')
    cd_release=read(TMP/'cd_released.json')
    start=next(json.loads(v) for v in (R/'logs/stages.log').read_text().splitlines() if '"CPU_START"' in v)
    check(cd['time']<=cd_release['time']<=pb['time']<=released['time']<=start['time'],'score order')
    devices=read('DEVICES.json')
    check(all(devices[i]['uuid']==EXPECTED[i] for x in devices['sessions'] for i in x['ids']),'physical identity')
    write('SEAL_TIMELINE.json',dict(cd_lock=cd['time'],cd_release=cd_release['time'],pb_lock=pb['time'],
        final_gpu_release=released['time'],first_cpu_score=start['time'],seal=released['lock'],device_sessions=devices['sessions']))
    fixed(R/'PB_PROTOCOL.json',pb['protocol'])
    fixed(R/'PB_PANEL.json',q['panel_sha'])
    fixed(TMP/'pb/predictions.json',pb['sha256'])
    raw=read(TMP/'pb/predictions.json')
    check(pb['identical_rigid_draws']==6140 and pb['checkpoints']=={'B1':MODEL_SHA,'orig':q['orig_sha']},'PB models')
    check(q['overlap_keys_PB428']==23 and q['strict_n']==291,'strict PB')
    samples=csvrows('PB308_B1_PER_COMPLEX.csv')
    check(len(samples)==12280 and len(set((z['model'],z['id'],int(z['seed'])) for z in samples))==12280,'PB ledger')
    for x in samples:
        m={'B-1_G2':'B1','SigmaDock_orig_G1':'orig'}[x['model']]
        r=raw[m][x['id']+'/'+x['seed']]
        fixed(TMP/'pb/generated'/m/x['id']/x['seed']/'pred.sdf',r['sha'])
        check(r['prior_sha']==x['prior'] and r['sha']==x['pred'],'PB slot')
    check(sum('Vinardo-PB5' in x['selected'] for x in samples)==614,'ranks')
    summary=read('SUMMARY_CD100.json')
    panels=summary['panels']
    slots=csvrows('SLOTS_CD100.csv')
    fixed(R/'SLOTS_CD100.csv',summary['slots'])
    p22=csvrows('PB22_CD100.csv')
    check(len(slots)==4000 and {r['arm'] for r in slots}==set(ARMS),'slots')
    accepted={(x['arm'],str(x['slot'])) for x in cd['slots'] if x['D2']['success']}
    check(accepted=={(x['arm'],x['slot']) for x in slots if int(x['success'])}=={(x['arm'],x['slot']) for x in p22}
         and len(p22)==len(accepted)==read('SCORING.json')['passes'],'D2 coverage')
    for x in slots:
        if x['id']=='24':check(all(not x[k] for k in ENERGY),'ID24')
    tests=read('PB22_AUDIT.json')['tests']
    check(len(tests)==22 and all(int(r['PB22'])==all(r[t]=='True' for t in tests) for r in p22),'strict PB22')
    stats=csvrows('PB308_B1_SUMMARY.csv')
    pairs=csvrows('PB308_PAIRED_VS_ORIG.csv')
    cdpairs=csvrows('PAIRED_CI_CD100.csv')
    check(len(stats)==192 and len(pairs)==288 and len(cdpairs)>=3*4*3*15,'CI tables')
    get=lambda a,k:a['metrics'][k]['mean']
    boss='Vinardo-PB5'
    def mainpb(panel,m='B-1_G2'):
        return next(v for v in stats if v['method']==boss and v['panel']==panel and v['band']=='all' and v['model']==m)
    def cap(v):return f"{v['joint_n']}/{v['n']} ({float(v['joint_pct']):.2f}%)"
    text=[]
    add=text.append
    add('# SigmaDesign V2 单权重封箱报告')
    add(f"本次使用 B-1 ema_5000.pt，SHA256 为 `{MODEL_SHA}`。训练、调参和选模次数均为 0。原版 SigmaDock 只在独立的 G1 对照进程加载。PB308 总账包含 4 个受体的 Vinardo 兼容性补算，原协议可直接评分的 303 例另列。")
    add('## 全能力总账')
    t=['| 任务 | 面板或生成臂 | 判据 | B-1 | 对照 |','|---|---|---|---:|---:|']
    for a in ARMS:
        s=panels['all'][a];v=panels['all'][a.replace('B1','M25')]
        t.append(f"| 从头生成 | {a} | 严格 PB 联合 | {s['PB22_n']}/1000 | M2.5 {v['PB22_n']}/1000 |")
    for panel in ('PB308','PB308_strict_no_U1_overlap'):
        t.append(f"| 晶体对接 | {panel} | Vinardo-PB5 联合 | {cap(mainpb(panel))} | 原版 {cap(mainpb(panel,'SigmaDock_orig_G1'))} |")
    for panel,x in growing.items():t.append(f"| 片段生长 | {panel} | 完整 PB | {x['passed']}/{x['n']} | 同权重 m29 归档 |")
    add('\n'.join(t))
    def gap(panel,band):
        r=next(v for v in pairs if v['method']==boss and v['panel']==panel and v['band']==band and v['endpoint']=='joint')
        return int(r['orig_only'])-int(r['B1_only'])
    total_gap=gap('PB308','all')
    diff=[]
    for a in ARMS:
        v=panels['all'][a]['PB22_n']-panels['all'][a.replace('B1','M25')]['PB22_n']
        diff.append(f"{a.split('_')[0]}-{a.split('_')[2]} {v/10:+.1f}")
    add(f"四个从头生成臂相对对应 M2.5 臂的严格全槽率差分别为 {'、'.join(diff)} 个百分点。盲对接的 B-1 G2 比原版 G1 少 {total_gap} 个联合成功，4–6 片段档少 {gap('PB308','4-6')} 例，7+ 档少 {gap('PB308','7+')} 例。去除 U1 历史重合后仍少 {gap('PB308_strict_no_U1_overlap','all')} 例。")
    add('生长数据引自 [m29 逐例表](../m29_b1_sm10a_multifrag_anchor/GROWING_B1.csv)。CD 的 30 条记录中有 15 条符合原评测条件，晶体组 30 条均符合。该任务本轮未重复执行。')
    add('## Official CrossDocked 100')
    add('每个口袋固定 10 个种子。B 复用 R1 固定袋和先验，C 由蛋白独立提袋。NN 和 A3 共用主轨，A3 只在触发后缀中使用排斥力。仅 D2 评分。条件率以内部通过槽为分母，全槽率包含所有失败。基础几何复用 m25 的八项判据，严格率要求 PoseBusters 0.6.5 dock 的 22 项均有值且通过，输入为未经松弛的世界坐标。')
    for panel,group in panels.items():
        add('### '+panel)
        t=['| 臂 | 通过/全槽 | 基础条件 | 严格条件 | 严格全槽 | 缺值槽 | 内碰失败率 | Dock 均值 |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for a in [a for v in ARMS for a in [v,v.replace('B1','M25'),v.replace('B1','U1')]]+['v7-final']:
            s=group[a]
            t.append(f"| {a} | {s['passed']}/{s['slots']} | {pct(get(s,'PB_basic_joint'))} | {pct(get(s,'PB22'))} | {pct(get(s,'PB22_e2e'))} | {s['missing_slots']} | {pct(get(s,'internal_steric_clash_fail'))} | {number(get(s,'dock'))} |")
        add('\n'.join(t))
    add('### 全槽严格率的配对差')
    t=['| B-1 臂 | 对照 | 差值（百分点） | 整口袋 95% CI |','|---|---|---:|---:|']
    for r in cdpairs:
        if r['panel']=='all' and r['metric']=='PB22_e2e':
            t.append(f"| {r['comparison']} | {r['reference']} | {100*float(r['delta']):+.2f} | [{100*float(r['delta_lo']):.2f}, {100*float(r['delta_hi']):.2f}] |")
    add('\n'.join(t))
    add('四臂相对 M2.5 的严格全槽率配对区间均跨过零。B-A3 相对 v7-final 的差值为 +3.8 个百分点，区间下界为 +0.6 个百分点。各比较均为未校正多重比较的逐项区间。')
    add('### 分子性质和碰撞')
    t=['| 生成臂 | Score | Min | Dock | QED | SA | 分子新颖 | 骨架新颖 | 多样性 | 软碰撞 | E85 | E90 | 最近距离 Å |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in ARMS:
        t.append('| '+a+' | '+' | '.join(number(get(panels['all'][a],k)) for k in [*ENERGY,'QED','SA','molecule_novel','scaffold_novel','within_macro','clash75','E85','E90','min_protein_A'])+' |')
    add('\n'.join(t))
    sc=read('SCORING.json')
    add(f"Vina 1.2.5 和 Meeko 0.7.1 使用固定种子 642014。{sc['passes']} 个通过槽按口袋哈希和规范 MolBlock 去重为 {sc['unique']} 个键。ID 24 保留生成分母，Vina 记 NA。能量单位为 kcal/mol，各项有效样本数见 SUMMARY_CD100.json。分子与骨架参考集分别为 142,890 和 49,507。多样性为同口袋有效产物两两 Morgan 指纹距离的口袋均值，软碰撞指存在低于 0.75 倍 Bondi 半径和的原子对。")
    unavailable=[x for x in slots if int(x['success']) and x['id']!='24' and any(not x[k] for k in ENERGY)]
    if unavailable:
        add(f"除 ID 24 外，另有 {len(unavailable)} 个生成通过槽的 Vina 项不全。Meeko 拒绝了同属口袋 7 第 74 槽的 B-NN 和 B-A3 两个配体的非有限 Gasteiger 电荷。其中 U00094 已用相同 SDF 单独复现。未替换电荷、分子或姿势，未计算的项记为 NA。各槽原因见 VINA_MISSING.csv。")
    csvout('VINA_MISSING.csv',[{k:r.get(k,'') for k in ['arm','id','slot','source','local_reason','dock_reason','score','min','dock']} for r in slots if int(r['success']) and any(not r[k] for k in ENERGY)])
    add('同一口袋中再按相同初始片段袋分组，仅统计至少两个成功样本的组。下列数值为组内两两指纹距离先取均值，再对组取均值。C 臂符合条件的重复袋较少。')
    add('，'.join(f"{a} 为 {number(get(panels['all'][a],'same_input_bag'))}（{panels['all'][a]['metrics']['same_input_bag']['n']} 组）" for a in ARMS)+'。')
    add('## PB308 晶体对接')
    add('上游 308 例中，7XPO_UPG 的 TYR A 226 缺少 Cα，沿用上游排除。合格 307 例分档为 116、139、52。历史归档缺少完整 20 种子对照，故独立补跑原版。B-1 使用 10 Å G2，原版使用 5 Å G1，差值同时包含权重与口袋定义的影响。使用已知结合口袋和配体拓扑，去除原配体构象后重新生成。每例 20 个刚体先验一致，世界坐标随口袋中心变化。')
    add('EDM 使用 40 步，ρ=3，最低时间为 0.005，无额外噪声。Vinardo 只做原位评分。PB5 的手性检查使用无构象拓扑，其余四项为键长、键角、内部碰撞和最小蛋白距离。按 −E × p⁴ 降序排序。完整 PDB 用于 redock，27 项合规且 RMSD 严格小于 2 Å 计联合通过。Oracle 使用参考结果，只用于回顾性诊断。')
    add('U1 历史训练与 PB428 共有 23 个 InChIKey 前 14 位键，其中 16 个合格复合物受影响。剔除后保留 291 例。该子集仅针对这一历史暴露定义。')
    for p in ['PB308','PB308_strict_no_U1_overlap']:
        add('### '+p)
        t=['| 组 | 排序 | B-1 命中 / 合规 / 联合 % | 中位 Å | 原版命中 / 合规 / 联合 % | 中位 Å |','|---|---|---:|---:|---:|---:|']
        for x in stats:
            if x['model']!='B-1_G2' or x['panel']!=p:continue
            y=next(v for v in stats if v['model']=='SigmaDock_orig_G1' and all(v[k]==x[k] for k in ['panel','method','band']))
            fmt=lambda z:' / '.join(f"{float(z[k+'_pct']):.2f}" for k in ['hit','valid','joint'])
            t.append(f"| {x['band']} ({x['n']}) | {x['method']} | {fmt(x)} | {number(x['median_rmsd_A'])} | {fmt(y)} | {number(y['median_rmsd_A'])} |")
        add('\n'.join(t))
        u=next(x for x in pairs if x['panel']==p and x['method']==boss and x['band']=='all' and x['endpoint']=='joint')
        add(f"主排序仅 B-1 通过 {u['B1_only']} 例，仅原版通过 {u['orig_only']} 例，共同通过 {u['both']} 例，共同失败 {u['neither']} 例。配对差 {float(u['delta_pp']):+.2f} 个百分点，95% CI [{float(u['lo_pp']):.2f}, {float(u['hi_pp']):.2f}]，双侧精确 McNemar p = {float(u['p_mcnemar_exact']):.4g}。")
    oracle={r['model']:int(r['joint_n']) for r in stats if r['method']=='Oracle-Joint' and r['band']=='all' and r['panel']=='PB308'}
    bo,oo=oracle['B-1_G2'],oracle['SigmaDock_orig_G1']
    miss_b=bo-int(mainpb('PB308')['joint_n'])
    miss_o=oo-int(mainpb('PB308','SigmaDock_orig_G1')['joint_n'])
    add(f"每例 20 个候选中，B-1 有 {bo} 例至少含一个联合成功构象，原版有 {oo} 例。主排序分别漏选 {miss_b} 例和 {miss_o} 例。因此 {total_gap} 例差距中，{oo-bo} 例来自候选覆盖数之差，{miss_b-miss_o} 例来自漏选数之差。这是计数分解，无法单独归因于主干或口袋半径。")
    hist=archive_match(samples)
    add('### 历史 30 例复核')
    add(f"原版 G1 的 600 个先验哈希均匹配 m27，非零种子有 {hist['nonzero_sha_equal']}/570 个 SDF 哈希相同。种子 0 采用本轮两臂统一分批，m27 的原版按 16 例分批，逐字节吻合 {hist['zero_sha_equal']}/30，最大 RMSD 差 {hist['zero_max_rmsd_diff']:.5f} Å，联合判定变化 {hist['zero_joint_flips']} 例。主排序联合结果相对历史 G1 改变 {hist['orig_top_joint_flips']} 例，相对 m29 的 B-1 改变 {hist['B1_top_joint_flips']} 例。本轮没有替换任何构象。")
    add('### 原协议可评分子集')
    add('锁定二进制拒绝了 7B2C_TP7 中 14 个 Xe、7D6O_MTE 中 2 个 Mo、7Q27_8KC 中 5 个 B 和 7WY1_D0L 中 2 个 Mo。307 例及 291 例的 Vinardo 两种排序均含兼容性补算，两臂只在 Vinardo 受体中移除了上述原子。PB 和接触分使用完整 PDB，预测构象未改变。以下子集排除这四例，六种排序及分层见 CSV 的 unmodified 行。')
    for p in ['PB308_unmodified','PB308_unmodified_strict_no_U1_overlap']:
        u=next(x for x in pairs if x['panel']==p and x['method']==boss and x['band']=='all' and x['endpoint']=='joint')
        add(f"{p} 的 Vinardo-PB5 联合率为 B-1 {cap(mainpb(p))}、原版 {cap(mainpb(p,'SigmaDock_orig_G1'))}。差值 {float(u['delta_pp']):+.2f} 个百分点，95% CI [{float(u['lo_pp']):.2f}, {float(u['hi_pp']):.2f}]，双侧精确 McNemar p = {float(u['p_mcnemar_exact']):.4g}。")
    add('## 复核')
    add(f"生产参考系最大 SE(3) 误差为 {gate['max_se3']:.3g}，双精度世界坐标回写最大误差为 {cd['max_writeback_A']:.3g} Å。代表 SDF 按槽序选择各层四臂首个共同成功槽，文本坐标按 SDF 精度舍入。两部分全部封存并释放 GPU 后启动 CPU 评分。配对区间使用种子 642011、2,000 次重采样，生成按整口袋抽样，对接按复合物抽样。逐项失败与缺值见 PB22_PER_CHECK.csv。")
    add('首次运行先在实验目录加载 code/env.sh，以项目 Python 在 CPU 上执行 code/pb_index.py 和 code/protocol.py。独立会话依次由 bash code/gpu.sh、bash code/pb_gpu.sh 和 bash code/score.sh 启动。PB308 会话启动前须完成 bash code/pb/prepare.sh。生成和评分均依赖原始只读资产与本地缓存。已完成的生成锁阻止重复开箱。')
    add('初始 Meeko 拒绝记录见 VINA_PREP_INCIDENT.json，评分续算使用 code/resume_score.sh。原版 Vinardo 解析异常由 code/pb/compat.py 逐个受体验证，补算和汇总使用 code/pb_finish.sh。仅发布公开账本、脚本和代表分子。')
    write('REPORT_M32_V2_SEAL_ZH.md','\n\n'.join(text)+'\n')
    check(not (R/'STOP.json').exists(),'latched')
    files=sorted([p for p in R.iterdir() if p.suffix in ['.json','.csv','.md'] and p.name!='FINAL_CHECKS.json']+
                 [p for p in (R/'code').rglob('*') if p.suffix in ['.py','.sh']]+[R/'.gitignore']+list((R/'cases').glob('*.sdf')))
    for p in files:
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
        if p.suffix=='.sh':subprocess.run(['bash','-n',str(p)],check=True)
        check(p.is_file() and not p.is_symlink() and p.stat().st_size<25000000,'public file')
    write('FINAL_CHECKS.json',dict(passed=True,training=0,tuning=0,selection=0,checkpoint=MODEL_SHA,release=read(TMP/'released.json'),
        part_a=dict(n=4000,additional_Vina_NA_slots=len(unavailable),PB22_evaluations=len(p22),max_world_A=cd['max_writeback_A'],cases=3,gate=gate['max_se3'],sha=lock['cd_sha']),
        part_b=dict(unmodified=303,vinardo_compat=4,n_per_model=6140,strict=291,rigid_pairs=6140,sha=lock['pb_sha'],primary=mainpb('PB308')),
        growing=growing,growing_sha256=sha(growthfile),time=now()))
    write('ARTIFACTS.sha256',''.join(sha(p)+'  '+str(p.relative_to(R))+'\n' for p in sorted(files+[R/'FINAL_CHECKS.json'])))
if __name__=='__main__':guard(main,'finish32')
