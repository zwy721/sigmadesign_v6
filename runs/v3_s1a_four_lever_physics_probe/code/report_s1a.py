from gates import *
NAME='REPORT_V3_S1A_FOUR_LEVER_ZH.md'
labels=dict(A1_Top1='A1 缩核 1',A1_Top3='A1 缩核 3',A2='A2 删片',A3_Top1='A3 串联 1',A3_Top3='A3 串联 3',
 B1='B1 γ0.50',B2='B2 γ0.25',B3='B3 γ0.10',B4='B4 γ0.25 口袋',C1='C1 Direct',C2='C2 Gentle',C3='C3 Gentle Top3',
 D1='D1 HardAnchor',D2='D2 SoftAnchor',D3='D3 PlacedGentle',Oracle3='C Oracle3',Oracle6='D Oracle6')
def fmt(x,d=3):return '—' if x is None else f'{x:.{d}f}'
def pct(x):return '—' if x is None else f'{100*x:.1f}%'
def score(x):return fmt(x['delta_Score'])+' ['+fmt(x['ci95_score_low'])+', '+fmt(x['ci95_score_high'])+']'
def report(outcome,audit):
    out=[]
    emit=out.append
    def table(headers,rows):
        cols=headers.split()
        emit('| '+' | '.join(cols)+' |')
        emit('|'+'---|'*len(cols))
        for values in rows:
            check(len(values)==len(cols),'columns')
            emit('| '+' | '.join(map(str,values))+' |')
        emit('')
    emit('# SigmaDesign V3 Stage 1A｜四杠杆零训练物理诊断\n')
    emit('　·　'.join('**'+key+' '+v['decision']+'**' for key,v in outcome.items())+'\n')
    emit('仅在开发面板做冻结 B-1 的物理探测。主表按原槽计数，回滚和无合法候选的槽保留基线。端到端通过要求内部成功且 PB22 全部观测为真。Score 和 LE 越负越好，差值为新减旧。全部候选决策和保护仅使用内部几何、组装、网络概率与已锁定的入池资格。\n')
    emit('## A　解碰撞与过剪保护\n')
    emit('C2 主池含 7 个内部失败槽和 6 个高碰撞内过槽。辅助池含 D1 的 11 个和 D2 的 65 个冲突槽。替换后候选按冻结概率先取最多 16 个，单连接扫描 12 个角度。瘦身预分采用原生 physical 的局部 Bondi E90 加跨片段非键合重叠，计数用 m33c 半径和拓扑跳数。先接收内部成功修复，高碰撞内过槽还需碰撞对与总能双降。串联在缩核未通过内部门控时回退到 A2。\n')
    aa=['A1_Top1','A1_Top3','A2','A3_Top1','A3_Top3']
    t=[]
    for a in aa:
        r=row(a,'C2_13')
        t.append([labels[a],r['accepted'],r['gains'],r['losses'],r['passes'],row(a,'C2_13_T1')['gains'],row(a,'C2_13_T2')['gains'],row(a,'D1_11')['passes'],row(a,'D2_65')['passes'],row(a,'aux_76')['passes']])
    table('臂 C2接收 C2新增 C2回退 C2通过/13 T1新增 T2新增 D1通过/11 D2通过/65 辅助通过/76',t)
    emit('A2 复用 Stage 0 Rule-Top1 Del-Gentle，追加 heavy ≥ 12。D1/36（7 个重原子）和 C2/48（8 个）从原先接受改为回滚。采用串联须替换及串联均零回退、替换至少新增 3 槽且串联通过数不低于 A2。C2 两种串联均新增 6 槽、损失 1 槽，净增与 A2 相同。'+
       '，'.join(k+' '+('通过' if r['adopt'] else '未通过') for k,r in outcome['A']['arms'].items())+'。\n')
    t=[]
    for n in (1,3):
        for a in (f'A1_Top{n}','A2',f'A3_Top{n}'):
            r=row(a,'C2_13_shared_rescue_Top'+str(n))
            t.append([n,labels[a],r['n'],*[fmt(r.get(m)) for m in ['heavy','Score','LE','QED','SA']]])
    emit('下表仅比较 C2 上替换与守卫删除共同救活的同一批槽，做描述性比较。\n')
    table('尝试上限 臂 共同救活 heavy Score LE QED SA',t)
    emit('## B　浅层修饰\n')
    emit('m33c 未保留独立完整概率文件。经授权，用原路径两次独立 FP32 前向。73/73 槽的全概率张量逐比特一致，γ=1 的 DI_actions.json、裸核与成品序列化字节匹配历史记录。四臂只在 CPU 修改空类先验，非空类顺序保持不变，完整保留 DecorIntra 门控。B4 另要求 4.5 Å 内至少两个蛋白重原子。\n')
    t=[]
    for a in ['B1','B2','B3','B4']:
        r=row(a)
        t.append([labels[a],r['changed'],r['passes'],r['losses'],score(r),fmt(r['delta_LE']),fmt(r['delta_QED']),fmt(r['delta_SA']),
             *[fmt(row(a,'added_'+z)['delta_Score']) for z in ['0','1','2plus']]])
    table('臂 结构变化 保持/73 损失 ΔScore[95%CI] ΔLE ΔQED ΔSA ΔScore₀ ΔScore₁ ΔScore₂₊',t)
    emit('γ=0.10 的平均 ΔScore 为 −0.24775 kcal/mol，距阈值仍差约 0.00225。所有缩放臂的配对区间上界均小于零，但效应量和 QED 未同时达标。\n')
    emit('最后三列按基线附加原子数分层。须同时保持至少 70 槽、损失至多 3 槽、ΔScore ≤ −0.25 且区间上界 < 0、ΔQED ≥ −0.02、ΔSA ≤ +0.20。\n')
    for a,cfg in outcome['B']['arms'].items():
        failed=[k for k,v in cfg.items() if k!='adopt' and not v]
        emit('- '+labels[a]+(' 全部过线' if not failed else ' 未过线项为 '+', '.join(failed)))
    emit('\n## C 与 D　同一 53 槽的扩核与增片\n')
    emit('C 的小核由真出口得分或离墙最远的回退规则决定。预对齐考察 40 个可行候选以内的几何排序。D 锁定每槽 ≥5 Å 的首选真出口。预评分使用裸核，最终保护按完整分子的 4.5 Å 接触蛋白重原子数。二者均须内过、零硬碰撞对，且多接触至少两个蛋白重原子。\n')
    emit('D 的端口合法性按模板 legal_options 在固定宿主方向上检查。318 个槽与探针组合中，13 个袋不可行，270 个在指定出口找不到模板代码互反且键长相容的端口，余 35 个只覆盖 12 槽。未换次优出口。其余 41 槽保留在分母中，因此当前六探针库最多给出 12 个接受槽。该覆盖限制使 15 槽门槛不可达。\n')
    t=[]
    for a in ('C1','C2','C3','Oracle3','D1','D2','D3','Oracle6'):
        x=row(a);y=row(a,scope='accepted');z=row(a,scope='accepted_PB22')
        cfg=outcome['C' if a in ('C1','C2','C3','Oracle3') else 'D']['arms'][a]
        t.append([labels[a],y['n'],y['passes'],pct(cfg['retention']),score(y),fmt(x['delta_Score']),*[fmt(z.get(k)) for k in ['LE','QED','SA']], '是' if cfg['quality'] else '否'])
    table('臂 接受 保持 接受集保持率 接受集ΔScore[95%CI] 全池ΔScore LE QED SA 质量达标',t)
    emit('LE、QED、SA 只在接收且 PB22 通过的集合上统计。C 纳入需通过 ≥15、保持率 ≥75%、接受集与全池 ΔScore 分别 ≤−0.40 和 ≤−0.20，质量阈值依次为 ≤−0.25、≥0.50、≤3.80。D 对应 ≥15、≥70%、≤−0.50、≤−0.25，以及 ≤−0.24、≥0.50、≤3.80。所有条件按锁定 JSON 同时判定。\n')
    w=read(TMP/'winner.json')
    emit('C 的 Gentle 首选和 Top3 均跨过预注册收益与质量线。首选保住 53/53，Top3 保住 52/53。Top3 在 53 槽的平均 Score 改善 0.421 kcal/mol，同时平均重原子数增加 3.434、LE 变差 0.028、QED 降低 0.055、SA 上升 0.424。这些代价的配对区间均未跨零。没有直接检验两臂之间的差异。D1 硬锚只接收 1 槽，重采样区间退化，不据此推断总体效应。D 的 PlacedGentle 仅 7 个接受槽，不能把局部收益外推到全部 53 槽。Oracle6 最多 8 个受保护的通过槽。即使如此，Oracle6 保持率与分数仍未触发物理淘汰线，不能据覆盖不足断言增片力学无效。\n')
    emit('D 仅在首选已按几何冻结后比较三组接受集，以 PB22 保持率乘以 −ΔScore 取最大。'+
         '，'.join(k+' '+fmt(v['product']) for k,v in w['aggregate'].items())+'。选用 '+w['arm']+' 补跑剩余合法探针。\n')
    emit('**Oracle3 与 Oracle6 只给出诊断上限。** 保留内部门控，在事后统计是否有至少一个通过 PB22，若有则描述原几何顺序中首个通过者，否则取首个内过且通过保护的候选。全程不按 Vina 挑分子。C3 只取内部门控首次接受者，其余候选只用于上限。未触发纳入、条件或淘汰门槛时，记为证据不足，不额外设阈值。\n')
    emit('## 统一面板对照\n')
    emit('C2 全 90 槽与共同 53 槽分别采用相同分母。未入该杠杆触发池的槽保持基线。下表列单调保护后结果，分数差用同槽两边均有值的结构计算，失败且无分子时不填零。全部无条件结果、接受集、分层和逐指标区间见两个汇总 CSV。\n')
    for panel in ('C2_53','C2_90'):
        emit('### '+panel+'\n')
        t=[]
        for a in labels:
            if a.startswith('Oracle'):continue
            x=row(a,panel)
            t.append([labels[a],x['passes'],x['gains']-x['losses'],score(x),*[fmt(x['delta_'+k]) for k in ['Min','Dock','LE','heavy','QED','SA']]])
        table('臂 PB22通过 净增 ΔScore[95%CI] ΔMin ΔDock ΔLE Δheavy ΔQED ΔSA',t)
    emit('配对 bootstrap 使用 seed 642011，每次按 30 口袋有放回重采样，保留口袋内所有种子。D1 与 C2 共享口袋块，D2 独立分层。共 2,000 次。条件分母为零的重采样不计，表中留存有效次数和完整配对数。区间跨零或含零的差异不作显著性结论。未校正多重比较，且各子集来自同一开发面板。\n')
    emit('## Stage 2 建议与审计\n')
    for lever,v in outcome.items():
        if lever=='A':action='保留通过门控的替换优先串联。' if v['decision']=='ADOPT_CASCADE' else '保留守卫删除作对照，暂不采用替换优先串联。'
        if lever=='B':action='只采用同时过线的空类缩放臂。' if v['decision']=='ADOPT_DECO_SHIFT' else '维持原空类先验，暂不固化统一缩放。'
        if lever in 'CD':
            action={'INCLUDE_IN_S2':'纳入保 k 扩核，优先使用 Gentle 单次替换和 Stop。将 Top3 留作扩大覆盖的对照，同时跟踪 LE、QED 与 SA 的退化。','CONDITIONAL_ORACLE':'先验证候选打分器，保留 Stop。','CONDITIONAL_HEAD_NEEDED':'先验证专用选片头。','NO_GO_ADD_PHYSICS':'暂停当前增片力学。','DROP':'移出本轮训练动作空间。','NOT_INCLUDED_INCONCLUSIVE':'证据不足，暂不纳入。'}[v['decision']]
            if lever=='D':action+='优先检查端口兼容覆盖，再判断是否需要学习选片。'
        emit(f"- **{lever} {v['decision']}**　{action}")
    emit(f"\n共享物理卡 4、5、6，逐卡物理号及 UUID 双锁、存量进程登记、新增进程冲突监测、PyTorch 合计 20% 显存上限。确定性 FP32、数学 SDP，关闭 TF32、自动混合精度和梯度。硬锚 17 步、软锚前 6 步核心漂移均为零。按原生 m29 片段归属保留核心所属辅助节点掩码，真实原子另验，蛋白与新片段无锚定。软锚第 6 步时间改为 0.25 并释放。其余路径不锚定。五种力学双跑逐比特一致。\n")
    emit('第一次 Gate-0 因 P2/P3 达不到 50% 兼容率停止。按授权只将这两类下限改为 45%，其他四类仍为 50%，收益和质量门控原文不变。按 rank 升序选首个，仓库 rank 先按重原子数、再按训练频率排序。P5 沿用原非芳香含 O/N 规则，选中环醚。\n')
    table('探针 core_id key SMILES heavy degree 兼容数',[[k,p['core_id'],p['key'],p['SMILES'],p['heavy'],p['degree'],p['compatible']] for k,p in read('GATE0.json')['probes'].items()])
    emit(f"资产 SHA256、47 个合成拦截测试、270 个基线终端、60 个口袋及 120 个受体文件均复核。训练、参数修改、选模均为零。{audit['attempts']} 个实际分支，按口袋和世界坐标哈希去重，{audit['new_structures']} 个新结构进入 PoseBusters 0.6.5 dock、Vina 1.2.5 / Meeko 0.7.1（seed 642014）及化学属性后评。未变结构沿用锁定值，断连无分子单列。审计仅覆盖获准资产，不遍历禁区。")
    emit('\n每个新结构都核查完整后置作业及 22 项输出列。未取得有效数值的 PB 子项按失败处理，原始空值保留。实际无分子分支 '+str(audit['no_molecule_count'])+' 个，未调用外部打分。已评新结构中 22 项全部可观测的有 '+str(audit['pb22_all_observed'])+' 个。')
    for miss in audit['pb22_undefined']:
        emit(f"- {miss['slot']}，{miss['arm']} 第 {miss['rank']} 候选，{', '.join(miss['checks'])} 缺测，PB22=0。")
    emit('\n这三项均为内部门控已拒绝的原始候选，独立重算仍缺测。D2/67 与 D2/57 缺少 UFF 参数，C2/192 未能生成完整的能量参考构象集。各自 22 项结果和输入文件哈希均已与独立重算核对。')
    emit('\n### 复核路径\n')
    emit('新目录中执行 `sha256sum -c ARTIFACTS.sha256` 可核对发布物。代码依赖本机锁定开发缓存。复跑入口 `bash code/start.sh 阶段名` 在独立 tmux 中启动，先核对对应 .work/logs 日志和完成标志再继续。顺序为 `lock → heads → plan → smoke → base / deco → score_base / score_deco`。首选完成后 `fallback` 依次处理 more 和 last、自动启动对应后评并锁定策略。D 首选接受集评完后 `winner → upper → score_upper`。评分完毕运行 `recheck → verify → ledger → final`。recheck 独立复核缺测值。extra、assist 为相同结构锁下的补算入口。')
    write(NAME,'\n'.join(out)+'\n')
