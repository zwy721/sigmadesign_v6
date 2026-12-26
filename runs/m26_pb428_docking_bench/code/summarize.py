from bench import *
import csv
from scipy.stats import binomtest
from audit import verify, verify_tables

def write_text(p, content):
    tmp = W / (p.name + '.tmp.' + str(os.getpid()))
    tmp.write_text(content, encoding='utf-8')
    tmp.replace(p)

def manifest():
    files = ['.gitattributes', '.gitignore', 'PREFLIGHT_PB428.json', 'SUMMARY_PB428.json',
             'FINAL_CHECKS.json', 'REPORT_PB428_DOCKING_ZH.md',
             'PB428_ARM_SUMMARY.csv', 'PB428_PER_COMPLEX.csv', 'PB428_PER_CHECK.csv',
             'PB428_PAIRED_CI.csv', 'PB428_STRATA.csv', 'code/bench.py', 'code/audit.py',
             'code/summarize.py', 'code/start.sh', 'code/publish.sh']
    assert all((R/f).is_file() and not (R/f).is_symlink() and (R/f).stat().st_size<10**7 for f in files)
    assert {'.work/', '*.pt', '*.sdf', '*.ckpt'} <= set((R/'.gitignore').read_text().splitlines())
    write_text(R/'ARTIFACTS.sha256', ''.join(f'{sha(R/f)}  {f}\n' for f in sorted(files)))
    subprocess.run(['sha256sum','--strict','--quiet','-c','ARTIFACTS.sha256'],cwd=R,check=True)

def table(file,rows):
    fields=list(dict.fromkeys(c for r in rows for c in r))
    with (R/file).open('w') as out:
        writer=csv.DictWriter(out,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def load_record(k,s,m,g):
    p=path(k,s,m,g)
    loc=W/'inputs'/k/str(s)
    row=dict(id=k,sample=s,model=m,grid=g,processed=0,hit=0,combined=0,valid=0,lt1=0,lt5=0)
    if (loc/'meta.json').exists():
        meta=read(loc/'meta.json')
        row.update({a:meta[a] for a in ['n','rotors','fragments','initial_rmsd','graph']})
    for f in (loc/'failed.json',p/'failed.json'):
        if f.exists():
            row.update(read(f))
            if row['stage']=='audit' and (p/'rank.json').is_file():
                rank=read(p/'rank.json')
                assert rank['sha']==sha(p/'pred.sdf')
                row.update(rank=rank['score'],output_sha=rank['sha'])
            if k=='7XPO_UPG' and row['stage']=='input':
                atoms={line[12:16].strip() for line in paths(k)[1].read_text().splitlines()
                       if line.startswith('ATOM  ') and line[17:26]=='TYR A 226'}
                assert atoms and 'CA' not in atoms
                row['reason']='Missing CA of TYR A 226 in upstream pocket'
            return row
    result=read(p/'pb.json')
    assert sha(p/'pred.sdf')==result['sha']==read(p/'rank.json')['sha']
    assert result['graph']==row['graph'] and result['id']==k and result['model']==m
    row.update(processed=1,rmsd=result['rmsd'],rank=read(p/'rank.json')['score'],prior_sha=result['prior_sha'],
        seconds=result['seconds'],output_sha=result['sha'],lt1=int(result['rmsd']<1),lt5=int(result['rmsd']<5))
    row.update({a:int(result[a]) for a in ['hit','combined','valid']})
    row.update({c:None if v is None else int(v) for c,v in result['checks'].items()})
    assert row['hit']==int(row['rmsd']<2) and row['combined']==row['hit']*row['valid']
    return row

def selected(rows):
    # A PB failure after a successful ranking must not change the Top-1 decision.
    top=max((r for r in rows if 'rank' in r),key=lambda r:(r['rank'],-r['sample']),default=rows[0])
    oracle=min((r for r in rows if r['processed']),key=lambda r:(r['rmsd'],r['sample']),default=rows[0])
    return top,oracle

def metrics(rows):
    n=len(rows)
    vals=[r['rmsd'] for r in rows if r['processed']]
    out=dict(n=n,processed_ok=len(vals))
    for c in ['lt1','hit','lt5','combined','valid']:
        out[c+'_n']=sum(r[c] for r in rows)
        out[c]=out[c+'_n']/n
    out.update(median=float(np.median(vals)) if vals else None,mean=float(np.mean(vals)) if vals else None,
               p75=float(np.percentile(vals,75)) if vals else None)
    return out

def compare(left,right,metric):
    assert [r['id'] for r in left]==[r['id'] for r in right]==IDS
    a=np.array([r[metric] for r in left])
    b=np.array([r[metric] for r in right])
    only_a=int(((a==1)&(b==0)).sum())
    only_b=int(((a==0)&(b==1)).sum())
    samples=np.random.default_rng(642011).integers(0,len(a),(2000,len(a)))
    low,high=np.quantile((a-b)[samples].mean(1),[.025,.975])
    return dict(metric=metric,delta=float((a-b).mean()),lo=float(low),hi=float(high),only_a=only_a,only_b=only_b,
        p=binomtest(only_a,only_a+only_b).pvalue if only_a+only_b else 1.,seed=642011,draws=2000)

def finish():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled to validate PB428 results')
    pre=read(R/'PREFLIGHT_PB428.json')
    dump(R/'FINAL_CHECKS.json',dict(passed=False,stage='CPU verification'))
    audit=verify(pre)
    cols=list(pre['rows'][0]['checks'])
    assert len(cols)==28 and cols[-1]=='rmsd_≤_2å'
    for m in MODELS[:2]:
        for g in (17,40):
            group=[r for r in pre['rows'] if r['model']==m and r['grid']==g]
            assert len(group)==10
            assert pre['stats'][m+str(g)]==dict(hits=sum(r['rmsd']<2 for r in group),
                within3=sum(r['rmsd']<3 for r in group),median=float(np.median([r['rmsd'] for r in group])),
                seconds=float(np.mean([r['seconds'] for r in group])))
    assert pre['stats'][MODELS[0]+'40']['within3']>=6
    # Preserve the original preflight and its digest when replaying the December run.
    budget=428*5*3*pre['stats'][MODELS[0]+'40']['seconds']/len(pre['devices'])/60
    if 'budget_minutes_3models_N5' in pre:
        assert pre['budget_minutes_3models_N5']==budget
    raw=[load_record(*j) for j in joblist(1)+joblist(2)]
    assert len(raw)==5136 and sum(r['processed'] for r in raw)==audit['rmsds_recomputed']
    data={(r['id'],r['model'],r['sample']):r for r in raw}
    assert len(data)==len(raw)
    variable_fragments=sum(len({data[k,MODELS[0],s].get('fragments') for s in range(5)}-{None})>1 for k in IDS)
    panels={}
    for m in MODELS:
        panels[m,'Random-1']=[data[k,m,0] for k in IDS]
        if m in MODELS[:2]:
            pairs=[selected([data[k,m,s] for s in range(5)]) for k in IDS]
            for ix,mode in enumerate(['Top-1','Oracle-5']):
                panels[m,mode]=[pair[ix] for pair in pairs]
    for k in IDS:
        for s in range(5):
            group=[data[k,m,s] for m in (MODELS if s==0 else MODELS[:2])]
            assert len({r['prior_sha'] for r in group if r['processed']})<=1
    stats=[];checks=[];strata=[];ci=[]
    for (m,mode),rows in panels.items():
        assert len(rows)==428
        info=dict(model=m,mode=mode)
        stats.append(dict(**info,**metrics(rows)))
        for c in cols:
            flags=[r.get(c) for r in rows if r['processed']]
            checks.append(dict(**info,check=c,passed=flags.count(1),failed=flags.count(0),
                missing=flags.count(None),unprocessed=428-len(flags),rate=flags.count(1)/428))
        for field,limits in [('fragments',[1,4,7]),('rotors',[0,4,7])]:
            for low,high in zip(limits,limits[1:]+[9999]):
                selected_rows=[r for r in rows if low<=r.get(field,-1)<high]
                if selected_rows:
                    label=str(low)+'+' if high==9999 else f'{low}-{high-1}'
                    strata.append(dict(**info,field=field,bin=label,**metrics(selected_rows)))
            missing=[r for r in rows if field not in r]
            if missing:strata.append(dict(**info,field=field,bin='NA',**metrics(missing)))
    for mode in ['Random-1','Top-1','Oracle-5']:
        for a,b in [(1,0),(1,2),(2,0)]:
            if (MODELS[a],mode) not in panels or (MODELS[b],mode) not in panels:continue
            for metric in ['hit','combined','valid']:
                ci.append(dict(mode=mode,model=MODELS[a],reference=MODELS[b],
                    **compare(panels[MODELS[a],mode],panels[MODELS[b],mode],metric)))
    for r in raw:
        for mode in ['Random-1','Top-1','Oracle-5']:
            r[mode]=int(any(r is item for item in panels.get((r['model'],mode),[])))
    for r in raw:
        if not r['processed']:continue
        assert r['valid']==int(all(r[c]==1 for c in cols[:-1]))
        assert r['rmsd_≤_2å']==int(r['rmsd']<=2)
        assert r['initial_rmsd']>.1
    assert len(stats)==8 and len(ci)==15
    assert all(c['passed']+c['failed']+c['missing']+c['unprocessed']==428 for c in checks)
    for m,mode in panels:
        for field in ('fragments','rotors'):
            assert sum(r['n'] for r in strata if (r['model'],r['mode'],r['field'])==(m,mode,field))==428
    failures=Counter((r['stage'],r['reason']) for r in raw if not r['processed'])
    failures=[dict(stage=k[0],reason=k[1],samples=v,
                   ids=sorted({r['id'] for r in raw if not r['processed'] and (r['stage'],r['reason'])==k}))
              for k,v in failures.items()]
    for file,rows in [('ARM_SUMMARY',stats),('PER_COMPLEX',raw),('PER_CHECK',checks),('PAIRED_CI',ci),('STRATA',strata)]:
        table('PB428_'+file+'.csv',rows)
    audit['csv_crosscheck']=verify_tables()
    summary=dict(arms=stats,checks=checks,ci=ci,strata=strata,failures=failures,models=pre['models'],audit=audit,
        preflight=pre['stats'],data=str(DATA),count=428,devices=read(W/'devices.json'),training=0,
        budget_minutes_3models_N5=budget,files=pre['files'],
        budget_from_preflight_seconds=True,original_budget_field_present='budget_minutes_3models_N5' in pre,
        variable_fragment_count_complexes=variable_fragments,
        min_preflight_initial_rmsd=min(x['initial_rmsd'] for x in pre['inputs'].values()),
        protocol=dict(posebusters=pre['version'],config='redock',valid_columns=cols[:-1],
                      upstream=pre['config'],upstream_default_points=25,main_points=41,main_updates=40,
                      seeds=[0,1,2,3,4],n5_models=MODELS[:2],random_seed=0,hit='rmsd < 2.0',
                      oracle='lowest RMSD, tie by smaller seed',top1='highest rank score, tie by smaller seed'),
        ranking='mean(exp(-((d-3.7)/1.2)^2)-4*max(0,2.7-d)^2), d=nearest receptor heavy atom, excluding water')
    dump(R/'SUMMARY_PB428.json',summary)
    write_report(summary)
    validate_report()
    checks_final=dict(passed=True,training=0,complexes=len(IDS),samples=len(raw),preflight_sha=sha(R/'PREFLIGHT_PB428.json'),
        checks=len(cols)-1,failed_samples=sum(1-r['processed'] for r in raw),matched_priors=True,strict_load=True,
        paired_tests=len(ci),paired_denominators=428,model_sha=pre['models'],audit=audit,
        report_matches_csv=True,failed_ids=sorted({r['id'] for r in raw if not r['processed']}))
    dump(R/'FINAL_CHECKS.json',checks_final)
    try:
        manifest()
    except Exception:
        dump(R/'FINAL_CHECKS.json',dict(passed=False,stage='artifact checksums'))
        raise
    print('Complete',checks_final)

def validate_report():
    text=(R/'REPORT_PB428_DOCKING_ZH.md').read_text()
    assert text.startswith('# PoseBusters') and text.count('\n')>50
    with (R/'PB428_ARM_SUMMARY.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==8
    for row in rows:
        if row['mode']!='Random-1':continue
        cells=[row['model'],row['processed_ok']]
        cells += [f"{row[c+'_n']}/428 ({float(row[c])*100:.2f}%)" for c in ('hit','combined','valid')]
        cells += [f"{float(row['median']):.3f}"]
        assert '| '+' | '.join(cells)+' |' in text

def write_report(summary):
    text=[]
    def paragraph(content):text.extend([content,''])
    def tab(head,rows):
        text.append('| '+' | '.join(head)+' |')
        text.append('|:---|'+'---:|'*(len(head)-1))
        for row in rows:
            assert len(row)==len(head)
            text.append('| '+' | '.join(map(str,row))+' |')
        text.append('')
    def pct(x):return f'{100*x:.2f}'
    def num(x):return f'{x:.3f}' if x is not None else 'NA'
    def label(x):return x.replace('M2.5_M2.6_Unified','Unified').replace('SigmaDock_orig','Orig').replace('M2_SMOnly_Ctrl','Ctrl')
    paragraph('# PoseBusters v2 · 428 个复合物零重训对接')
    arms={(r['model'],r['mode']):r for r in summary['arms']}
    singles=[arms[m,'Random-1'] for m in MODELS]
    base,unified,ctrl,u1=singles
    paragraph(f"**40 步单样本，统一模型有 {unified['combined_n']}/428（{pct(unified['combined'])}%）同时满足 RMSD < 2 Å 和 PB-Valid。** "
              f"原版 SigmaDock 为 {base['combined_n']}/428（{pct(base['combined'])}%），纯小分子对照为 {ctrl['combined_n']}/428（{pct(ctrl['combined'])}%），U1 为 {u1['combined_n']}/428（{pct(u1['combined'])}%）。")
    paragraph('## 四模型主表 · Random-1')
    paragraph('固定种子 0，每个复合物取一个预测。命中指对称性校正重原子 RMSD < 2 Å，联合成功要求同时通过全部 PB 检查。失败保留在 428 例中，RMSD 分布仅统计可计算的预测。')
    tab(['冻结主干','处理成功','RMSD < 2 Å','RMSD < 2 Å 且 PB-Valid','PB-Valid','中位 RMSD (Å)'],
        ([r['model'],r['processed_ok'],*[f"{r[c+'_n']}/{r['n']} ({pct(r[c])}%)" for c in ('hit','combined','valid')],num(r['median'])] for r in singles))
    differences={(r['reference'],r['metric']):r for r in summary['ci']
                 if r['mode']=='Random-1' and r['model']==MODELS[1]}
    def contrast(ref,metric):
        r=differences[ref,metric]
        return f"{100*r['delta']:+.2f} 个百分点（95% CI [{100*r['lo']:+.2f}, {100*r['hi']:+.2f}]）"
    paragraph(f"统一模型相对原版的联合成功率差为 {contrast(MODELS[0],'combined')}。两者 PB-Valid 相近，命中率从原版的 {pct(base['hit'])}% 降至 {pct(unified['hit'])}%，主要差距在对接定位。")
    paragraph(f"相对纯小分子对照，统一模型的命中率差为 {contrast(MODELS[2],'hit')}，联合成功率差为 {contrast(MODELS[2],'combined')}。后者区间包含零。仅凭这组冻结权重的对比，无法把相对原版的全部降幅归因于加入多肽。")
    paragraph('## 各档精度与五样本选择')
    paragraph('Orig、Unified、Ctrl 分别指主表前三个模型。Top-1 按预测与受体的接触评分从五个样本中选一。Oracle-5 用真实 RMSD 选最小值，仅衡量采样覆盖，表中的 PB 与联合成功均在该姿态上计算。RMSD 的中位数、均值、P75 以 Å 计。')
    tab(['模型','口径','处理成功','<1 Å %','<2 Å %','<2 Å 且 PB %','PB %','<5 Å %','中位数','均值','P75'],
        ([label(r['model']),r['mode'],r['processed_ok'],*[pct(r[c]) for c in ['lt1','hit','combined','valid','lt5']],*[num(r[c]) for c in ['median','mean','p75']]] for r in sorted(summary['arms'],key=lambda r:['Random-1','Top-1','Oracle-5'].index(r['mode']))))
    paragraph(f"五样本 Top-1 下，Unified 和 Orig 的联合成功率分别为 {pct(arms[MODELS[1],'Top-1']['combined'])}% 和 {pct(arms[MODELS[0],'Top-1']['combined'])}%。即使用真实 RMSD 选择，Unified 也只在 {arms[MODELS[1],'Oracle-5']['hit_n']} 例中采到命中姿态，低于原版单样本的 {base['hit_n']} 例。单靠改进排序无法弥合差距。")
    paragraph('## 成对差异')
    paragraph('差值为前者减后者，单位为百分点。复合物级配对 Bootstrap 重采样 2,000 次，种子 642011。McNemar 双侧精确检验基于不一致对，未校正多重比较。')
    tab(['口径','前者','后者','指标','差值','95% CI','仅前者成功','仅后者成功','p'],
        ([r['mode'],label(r['model']),label(r['reference']),{'hit':'<2 Å','valid':'PB','combined':'<2 Å 且 PB'}[r['metric']],f"{r['delta']*100:+.2f}",f"[{100*r['lo']:+.2f}, {100*r['hi']:+.2f}]",r['only_a'],r['only_b'],f"{r['p']:.3g}"] for r in summary['ci']))
    paragraph('## 定义与预检')
    paragraph('本地 428 个目录共 1,712 个原始文件。按字典序等距取 10 例，采用 SigmaDock 的多姿态 SDF 随机选取逻辑，固定种子 0 确定同一参考姿态与口袋。口袋按 5 Å 整残基裁剪，距离噪声 0.5 Å，中心截断 6 Å，中心噪声 0.25 Å，蛋白坐标扰动 0.02 Å。配体只保留化学拓扑和立体标签，清空构象后用 ETKDGv3 与 MMFF 生成起始构象。采用 canonical 碎片化及原生随机平移与旋转先验。')
    paragraph(f"预检中，生成构象与晶体坐标直接比较的最小 RMSD 为 {summary['min_preflight_initial_rmsd']:.2f} Å（未做刚体对齐）。代码另断言清除构象后配体构象数为零，并核对入图坐标与 ETKDG 结果一致。参考配体仅用于提取拓扑、定义标准口袋和审计。")
    backbone=summary['audit']['backbones']
    paragraph(f"四份权重均通过 SHA256 校验，在同一 SigmaDockDenoiser 中严格加载 EquiformerV2 主干。Orig 取原版 EMA，Unified 取 M2.5。经逐字节核对，M2.5 与 M2.6 主干的 {backbone['m25_m26_identical_state_entries']:,} 个状态条目均一致，其中包含 {backbone['parameter_tensors']} 个参数张量（{backbone['parameters']:,} 个参数）。相同复合物、种子在各模型间共享输入图和先验。使用 FP32 确定性推理，关闭 TF32，无微调或外力修正。")
    paragraph('本机上游 scripts/sample.py 与 conf/sampling/base.yaml 默认单种子、25 个时间点，后处理配置为 GNINA/Vinardo 和 redock，未指定唯一的跨种子排序规则。本次沿用原生采样器的 EDM 网格，按评测要求设 41 个时间点、40 次 Euler 更新，ρ=3，终点 0.005，噪声尺度 0。预检另测 M2_OPEN_BASE 的 17 步三次幂网格，噪声从 0.1 二次衰减。')
    tab(['模型','更新步数','命中数/10','<3 Å 数/10','中位 RMSD (Å)','秒/例'],
        ([label(m),g,v['hits'],v['within3'],num(v['median']),num(v['seconds'])] for m in MODELS[:2] for g in (40,17) for v in [summary['preflight'][m+str(g)]]))
    paragraph(f"两种网格下 Unified 的预检命中数相同，17 步的中位 RMSD 略高，故全量采用 40 步。按三卡各一进程的预检时间估算，三模型各五样本约需 {summary['budget_minutes_3models_N5']:.1f} 分钟。先完成四模型单样本，再对原版和统一模型补齐种子 1 至 4。")
    paragraph('Top-1 使用自定义无参考接触评分。取每个配体重原子到最近受体重原子的距离 d（Å），排除水。对 exp(−((d−3.7)/1.2)²) − 4 max(0,2.7−d)² 取平均，选分数最高者，平分时选较小种子。评分函数只读取预测与受体，不读取参考配体、RMSD 或 PB 结果。')
    paragraph('PoseBusters 0.6.5 的 redock 配置实际给出 27 项加载、身份、化学和几何检查及 1 项 RMSD 判定。PB-Valid 要求前 27 项均通过，缺失计作未通过。采用 full_report 的对称性校正重原子 RMSD，保留受体坐标系。主表严格小于 2 Å，官方布尔列采用 ≤2 Å。')
    audit=summary['audit']
    paragraph(f"独立 CPU 复核覆盖 {audit['graphs_verified']:,} 份输入图、{audit['ranks_recomputed']:,} 个评分和 {audit['redock_replayed']:,} 个完整 redock 结果（含 20 个额外的 17 步预检预测）。重放的 RMSD 和全部布尔判定均与缓存一致。")
    paragraph('## 逐项失败数')
    counts={r['check']:r['failed'] for r in summary['checks'] if r['mode']=='Random-1' and r['model']==MODELS[1]}
    paragraph(f"Unified 单样本最常见的失败为距蛋白过近（{counts['minimum_distance_to_protein']} 例）和距有机辅因子过近（{counts['minimum_distance_to_organic_cofactors']} 例）。蛋白体积重叠、内部能量、四面体手性分别失败 {counts['volume_overlap_with_protein']}、{counts['internal_energy']}、{counts['tetrahedral_chirality']} 例。同一预测可能同时失败多项，末行 RMSD 单列，不计入 PB-Valid。")
    for mode in ['Random-1','Top-1','Oracle-5']:
        group=[r for r in summary['checks'] if r['mode']==mode]
        models=list(dict.fromkeys(r['model'] for r in group))
        index={(r['model'],r['check']):r for r in group}
        paragraph(mode+' 各格为明确失败数 / 缺失数，未处理样本另计。')
        tab(['检查']+[label(m) for m in models],([c]+[f"{index[m,c]['failed']} / {index[m,c]['missing']}" for m in models] for c in dict.fromkeys(r['check'] for r in group)))
    paragraph('## 柔性分层')
    strata={(r['model'],r['bin']):r for r in summary['strata'] if r['mode']=='Random-1' and r['field']=='fragments'}
    def detail(i,key,metric='hit'):
        r=strata[MODELS[i],key]
        return f"{r[metric+'_n']}/{r['n']}"
    paragraph(f"Unified 单样本在 1–3、4–6、7+ 片段组分别命中 {detail(1,'1-3')}、{detail(1,'4-6')}、{detail(1,'7+')}，7+ 片段组联合成功 {detail(1,'7+','combined')}。多片段组绝对表现最低，但与 Orig 相比，4–6 片段组少命中 {strata[MODELS[0],'4-6']['hit_n']-strata[MODELS[1],'4-6']['hit_n']} 例，贡献了最大的命中数差距。")
    paragraph(f"各层比例以该层例数为分母。四模型单样本共用种子 0 的分组。有 {summary['variable_fragment_count_complexes']} 个复合物在不同种子下片段数变化，五样本按选中姿态的片段数分组，组成员可能不同。NA 为建图失败，无法分层。")
    tab(['模型','口径','分层','区间','例数','<2 Å %','PB %','联合 %','中位 RMSD'],
        ([label(r['model']),r['mode'],'片段' if r['field']=='fragments' else '可旋转键',r['bin'],r['n'],pct(r['hit']),pct(r['valid']),pct(r['combined']),num(r['median'])] for r in summary['strata']))
    paragraph('## 失败样本')
    tab(['复合物','环节','原因','样本数'],([', '.join(r['ids']),r['stage'],r['reason'],r['samples']] for r in summary['failures']))
    paragraph('7XPO_UPG 的蛋白 A 链 TYR 226 缺 Cα，上游构造蛋白图时无法索引该残基。5 个种子均失败，涉及 4 个种子 0 预测和两个模型各 4 个追加预测。未修补原结构，所有口径均计入这 1 个失败复合物。')
    paragraph('逐样本结果和选中标记见 [PB428_PER_COMPLEX.csv](PB428_PER_COMPLEX.csv)。[原始预检记录](PREFLIGHT_PB428.json) 保留数据路径、权重摘要、网格及逐例耗时。[汇总](SUMMARY_PB428.json) 中的预算按预检原版 40 步平均耗时 × 428 × 5 × 3 ÷ 3 张卡换算为分钟。[最终自检](FINAL_CHECKS.json) 记录复核覆盖。')
    write_text(R/'REPORT_PB428_DOCKING_ZH.md','\n'.join(text))
