"""Generate only from completed validations, paired tasks and sealed Vina results."""
from stats7 import *
from figures7 import learning,compare
import xml.etree.ElementTree as ET
import math

def fmt(v,scale=1,digits=3):
    if v is None:return '—'
    return f'{v*scale:.{digits}f}'
def render(doc,ci,s1,s2,dag,choice1,choice2,tests,sc,audit=None):
    m=doc['metrics']
    def row(a,k,ref=ARMS[0]):
        return next(r for r in ci if r['reference']==ref and r['arm']==a and r['metric']==k)
    def paired(a,k,mul=1,ref=ARMS[0]):
        r=row(a,k,ref)
        return '，'.join(fmt(r[t],mul,2 if mul==100 else 3) for t in ('matched_difference','matched_low','matched_high'))
    def metric(a,k):return m[a][k]['value']
    def pct(a,k):
        q=m[a][k]
        if not q['n']:return '—'
        return f"{round(q['n']*q['value'])}/{q['n']} ({q['value']:.1%})"
    text=[]
    put=text.append
    def table(headers,rows):
        def line(xs):return '| '+' | '.join(map(str,xs))+' |'
        put(line(headers))
        put(line(['---']*len(headers)))
        text.extend(line(xs) for xs in rows)
        put('')
    put('# SigmaDesign v7-1a｜裸核方向专训与真实轨迹纠错\n')
    put(f"在固定 30 个开发口袋的 90 个槽中，基线完整通过 {pct(ARMS[0],'success')}，专训后为 {pct(ARMS[1],'success')}，最终为 {pct(ARMS[2],'success')}。")
    r=row(ARMS[2],'success')
    put(f"最终模型相对基线的通过率变化为 {r['difference']*100:+.2f} 个百分点，95% 区间为 [{r['diff_low']*100:.2f}, {r['diff_high']*100:.2f}]。"+
        ('区间包含零，未能确立通过率存在变化。' if r['diff_low']<=0<=r['diff_high'] else ('区间全为正。' if r['diff_low']>0 else '区间全为负。')))
    for key,label in [('bad_direction','方向'),('n_targets_bad','目标键长')]:
        v=row(ARMS[2],'fail_'+key)
        change='增加' if v['net_reduction']<0 else '减少'
        put(f"{label}失败消除 {v['fixed']} 槽，新增 {v['introduced']} 槽，净{change} {abs(v['net_reduction'])} 槽。")
    if audit:
        s=row(ARMS[1],'success')
        put(f"专训组比基线高 {s['difference']*100:.2f} 个百分点，95% 区间 [{s['diff_low']*100:.2f}, {s['diff_high']*100:.2f}]，尚无明确提升。")
        if r['diff_high']<0 and not choice2['fallback']:
            put('**建议保留现有 Hybrid 基线。** DAgger 的代理验证指标改善，未转化为完整生成的改善。本轮保留事先规定的验证选择结果，仅将最终权重用于复现和研究，不据开发测试表现换回专训权重。\n')
    put('本轮只在固定开发面板上验收，未读取 Official 100 测试数据。开发口袋已用于此前的后端研究，不能视为新的独立外部测试。\n')
    put('![通过率、两类失败及 Vina Min 的配对差值](PAIRED_EFFECTS.svg)\n')
    put('## 训练与选择\n')
    put('冻结 SigmaDock、C1b、C0 和 Deco ArmA。以 C0 初始化标准 ConnectionDecoder(128)，推理始终只调用 C1b 与一个方向解码器。输入仅含真实口袋的 CrossDocked 裸核复合物，无 GEOM 样本或口袋丢弃。两个阶段均采用确定性 FP32，关闭 TF32、AMP 与 cuDNN benchmark。\n')
    put('共用有效批量 16，按片段数和候选数动态分包。AdamW 权重衰减 0.01，梯度裁剪 1.0。专训学习率 0.0001，预热 500 步后余弦衰减。纠错学习率从 0.00003 余弦衰减。加噪时间按 50%、30%、20% 在 [0.002, 0.25]、[0.25, 0.60]、[0.60, 0.90] 内均匀抽取。\n')
    put('参考边以 clean_cost 和 τ = 0.2676618005 Å 构造软目标，方向交叉熵先对分子内的边取均值。两端任一余弦低于 0.35 或目标键长误差超过 0.35 Å 即为违规。总损失为方向交叉熵加 0.5 倍违规概率质量和 0.1 倍正负类平衡边 BCE。若某条边所有候选都违规，其惩罚恒为 1，不能提供槽间区分梯度。\n')
    put(f"第一阶段在固定 512 个样本上按 NLL 选出第 {choice1['best_step']:,} 步。第二阶段同时评估静态集和 128 条固定真实验证轨迹，对两个 NLL 等权求均值。专训权重作为第 0 步参评，并列时保留较早权重。"+
        ('纠错未改善联合指标，最终回退至专训权重。' if choice2['fallback'] else f"最终采用纠错第 {choice2['best_step']:,} 步。"))
    put('\n![专训与纠错验证曲线](LEARNING.svg)\n')
    table(['阶段','步数','静态 NLL','Top-1','键长 MAE / Å','违规质量','轨迹 NLL','选择值'],
        [[s,r['step'],fmt(r['static']['direction_NLL'],1,5),f"{r['static']['top1']:.2%}",fmt(r['static']['target_MAE_A']),fmt(r['static']['bad_mass']),
        fmt(r.get('proxy',{}).get('direction_NLL'),1,5),fmt(r['score'],1,5)] for s,rows in [(1,s1),(2,s2)] for r in rows])
    put('Top-1 以命中 clean_cost 最低的任一并列槽计。验证键长误差针对当前带噪位姿，后文的生成误差取终态。\n')
    put(f"从训练集按父体均匀抽取 1,000 个不同父体，每个抽一条 2–10 片段样本。用专训方向头执行最多 17 步的主轨，保存进入第 6、10、14、16 步前的姿态。真值边和干净方向分布保留，违规标志按当前状态重算。五类难例共 {dag['hard']} 条，成功 {dag['successes']} 条，其他 {dag['other']} 条。选入 {dag['sampled_successes']} 条成功轨迹，其中为平衡而重复抽取 {dag['success_replacement']} 条。合计 {dag['train_states']:,} 个训练状态，验证代理集另有 {dag['proxy_states']} 个状态，均通过有限性核验。每五步使用 5、5、5、5、4 个真实轨迹样本，每步分别取两类均值并按 70% 原始、30% 轨迹加权。\n")
    rejected=dag.get('rejections',[])
    train_rej=[v for v in rejected if v['split']=='train']
    if rejected:
        proxy_note='验证代理集全部按原名单完成，未使用候补。' if len(rejected)==len(train_rej) else f'验证集中有 {len(rejected)-len(train_rej)} 条轨迹触发拒绝，按固定次序补齐。'
        put(f"共尝试 1,000 条训练主轨，{1000-len(train_rej)} 条到达终态，{len(train_rej)} 条在运动保护检查处终止，计入其他失败。每个父体仅尝试一次。被拒轨迹保留实际观测帧，不续推、不补帧，也不标为上述五类终态难例。{proxy_note}所有检查点使用完全相同的 128 条轨迹。\n")
        put('第一次持续外移由旧采样器以 FloatingPointError 报出，导致采集器中断。复核该轨迹的 420 个标量和 14 个张量均为有限值。修复后，仅把有具名几何拒绝、有限现场、匹配任务号和种子的事件按单条拒绝处理。原始阈值保持不变，记录见 incident_s2_01。\n')
    put('## 端到端配对结果\n')
    put('复用 R1_CD_Reg 的固定提议袋，温度 0.85，种子 14317、28109、46703。逐槽核对袋、口袋、初始先验哈希与各随机流，三组分别重跑主轨和 A3_Ref_B90_M 后端，装饰均用 Deco ArmA D0。对 30 个口袋有放回抽取 2,000 次，每次携带全部种子与三组结果，随机种子 642011。区间取 2.5% 与 97.5% 分位数。\n')
    table(['组','完整通过','Pass@3','严格通过','连通','physical','细化触发'],[[a]+[pct(a,k) for k in ['success','Pass@3','strict','connected','physical','trigger']] for a in ARMS])
    put('严格通过要求在完整通过的基础上实际新增装饰。Pass@3 以口袋为单位，任一种子完整通过即计入。physical 沿用裸核的有效、连通、绝对键长、碰撞和区域约束。\n')
    if audit:
        put('### 为什么代理指标和端到端结果不同\n')
        before,selected=s2[0],min(s2,key=lambda r:r['score'])
        put(f"从专训权重到选中的纠错权重，固定轨迹 NLL 从 {before['proxy']['direction_NLL']:.4f} 降到 {selected['proxy']['direction_NLL']:.4f}，静态 NLL 从 {before['static']['direction_NLL']:.4f} 升到 {selected['static']['direction_NLL']:.4f}。等权平均从 {before['score']:.4f} 降到 {selected['score']:.4f}，故未触发回退。代理轨迹来自专训模型，评估的是这些固定姿态下对真值方向的拟合。端到端回放时，每次方向决策都可能改变下一步位姿和后续选边输入。\n")
        table(['组','主轨直接成功','主轨失败后获救','主轨成功后丢失','最终完整通过'],[[a]+[audit['trajectories'][a][k] for k in ['main_success','rescued','lost_after_main','success']] for a in ARMS])
        table(['相对基线','首步边集合不同','首步同边但方向不同','更新一次后位姿不同','主轨终点边集合不同','新通过','丢失通过'],
              [[a]+[audit['comparison'][a+' vs '+ARMS[0]][k] for k in ['k0_different_edges','k0_same_edges_different_directions','first_pose_different','terminal_edges_different','gained','lost']] for a in ARMS[1:]])
        drift=audit['comparison'][ARMS[2]+' vs '+ARMS[0]]
        put(f"相对基线，最终版有 {drift['k0_same_edges_different_directions']} 槽首次决策选边相同而方向不同，主轨终点有 {drift['terminal_edges_different']} 槽的边集合不同。即使 C1b 权重固定，模型在不同位姿上作出的选择仍会分化。细化前基线主轨成功 {audit['trajectories'][ARMS[0]]['main_success']} 槽，最终版成功 {audit['trajectories'][ARMS[2]]['main_success']} 槽。单次实验无法将这种差异单独归因于标签、采样比例或几何损失。\n")
    put('### 失败归因\n')
    put('同一失败可含多个标签。净减少为基线失败数减当前组失败数，正值表示改善。\n')
    table(['失败标签','基线','专训','最终','专训净减少','最终消除','最终新增','最终净减少'],
        [[k]+[round(metric(a,'fail_'+k)*90) for a in ARMS]+[row(ARMS[1],'fail_'+k)['net_reduction']]+
        [row(ARMS[2],'fail_'+k)[f] for f in ['fixed','introduced','net_reduction']] for k in doc['failures']])
    put('### 终态几何与耗时\n')
    table(['组','跨片段 MAE / Å','方向余弦','软碰撞','主轨 / 秒','单槽均值 / 秒','中位 / 秒','P95 / 秒'],
        [[a,fmt(metric(a,'length_MAE_A')),fmt(metric(a,'direction_cos')),pct(a,'full_clash75'),fmt(metric(a,'raw_s')),fmt(metric(a,'standalone_s')),
          fmt(doc['timing'][a]['median_s']),fmt(doc['timing'][a]['p95_s'])] for a in ARMS])
    put('跨片段误差按所有可用键汇总，方向余弦仅统计模板秩至少为 2 的可辨识端点。软碰撞率以通过分子中至少出现一对小于 0.75 倍 Bondi 半径和的配体与蛋白重原子为准。按槽轮换运行次序，CUDA 同步计时，单槽耗时为主轨、实际触发的细化与装饰耗时之和。\n')
    for a in ARMS[1:]:
        r=row(a,'standalone_s')
        conclusion='区间跨零，不能证明严格零延迟。' if r['diff_low']<=0<=r['diff_high'] else ('测得耗时增加。' if r['diff_low']>0 else '测得耗时下降。')
        put(f"{a} 相对基线平均变化 {r['difference']:+.3f} 秒，95% 区间 [{r['diff_low']:.3f}, {r['diff_high']:.3f}]。{conclusion}\n")
    put('### Vina 与优化后复查\n')
    put(f"Vina 1.2.5 使用相同受体和口袋盒，种子 642014，网格 0.375 Å，原位 Score 后最多 200 步局部优化。共 {sc['unique']} 个独立受体与分子输入，其中 {sc['reused_from_v66a']} 个精确复用历史结果。对所有已生成且可解析的分子计分，缺失逐槽记为 NA。优化前后按各自片段映射复查方向、键长、几何及立体标记。优化结果不改变原始通过标签。\n")
    table(['通过集','评分数','Score','Min','几何通过','立体保持','两者通过','优化后软碰撞'],
        [[a+' / '+kind,m[a][kind+'_Score']['n'],fmt(metric(a,kind+'_Score')),fmt(metric(a,kind+'_Min'))]+
         [pct(a,kind+'_'+k) for k in ['optimized_geometry','unchanged_stereo','optimized_valid','optimized_clash75']] for a in ARMS for kind in ['full','bare']])
    table(['所有可评分完整分子','个数','Score','Min','优化后几何与立体通过'],[[a,m[a]['full_Score_available']['n'],fmt(metric(a,'full_Score_available')),fmt(metric(a,'full_Min_available')),pct(a,'full_optimized_valid_available')] for a in ARMS])
    if audit:
        pair=row(ARMS[2],'full_Min')
        total=sum(v['success'] for v in audit['trajectories'].values())
        put(f"270 个槽中有 {sc['counts']['full_OK']} 个生成了可评分的完整分子，另外 {sc['counts']['full_NA']} 个因不连通未生成完整分子。全部 {total} 个完整通过槽均有 Score 和 Min。与基线共同通过的槽数，专训为 {row(ARMS[1],'full_Min')['matched_units']}，最终版为 {pair['matched_units']}。最终版在这些配对槽上的 Min 差为 {pair['matched_difference']:+.3f} kcal/mol。各组通过集的绝对均值受通过样本变化影响。\n")
    put('### 同槽配对差值与 95% 区间\n')
    put('每格依次为差值、下限、上限。比率使用百分点。Vina 单位为 kcal/mol，限双方均通过且有评分的槽。逐项分母、全部失败标签、按组通过集差值与同槽差值见 [配对区间](PAIRED_CI.csv)。\n')
    table(['指标','专训 − 基线','最终 − 基线','最终 − 专训'],[[label]+[paired(a,k,scale,b) for b,a in itertools.combinations(ARMS,2)] for label,k,scale in [
        ('完整通过','success',100),('Pass@3','Pass@3',100),('严格','strict',100),('连通','connected',100),('physical','physical',100),
        *[(k,'fail_'+k,100) for k in FAIL[:5]],('键长 MAE / Å','length_MAE_A',1),('方向余弦','direction_cos',1),
        ('软碰撞','full_clash75',100),('Score','full_Score',1),('Min','full_Min',1),('优化后复查通过','full_optimized_valid',100),('单槽秒数','standalone_s',1)]])
    put('## 审计与边界\n')
    put('训练集 77,279 条。原始验证集 5,197 条，排除 793 条留出父体样本及 8 条训练集已见口袋样本，去重后共排除 797 条。余下 4,400 条用于选模。test_dev 固定为 30 个口袋，涉及 26 个父体。三组间父体图 ID、规范异构 SMILES 哈希和口袋 SHA-256 均无交集。官方隔离依据为 v6-1 排除图 ID 与 v6-4a 对完全相同原始数据的已锁定零交集审计，未另读官方测试文件。若忽略立体信息，仅按 InChIKey 前 14 位统计，旧原始训练与验证集分别存在 13 和 1 个与官方相同的连接骨架标识。\n')
    put(f"物理 GPU 3。{tests['slot_count']:,} 个方向分数在同一推理条件和同一可训练条件下均与 C0 逐位相等。9 次 SE(3) 变换最大差为 FP64 {max(q['decoder_fp64'] for q in tests['se3']):.3g}，FP32 {max(q['end_to_end_fp32'] for q in tests['se3']):.3g}。底座有梯度的参数为 {tests['frozen_grad_count']} 个。4 个 A3 对照槽的最大坐标差为 {max(max(q['max_diff_A'].values()) for q in tests['zero']):.3g} Å。\n")
    put('首次预检的配置哈希录入缺一位，已按历史清单修复。初次 C0 测试混用了两种参数梯度标志，CPU 跟踪在第一层自注意力发现矩阵乘法路径差异。同条件复测保留全部槽和零容差，另保留异条件差值作为诊断。现场见 incident_s0_01 与 incident_s0_02。\n')
    if audit:
        put(f"全量复核中，基线与历史 A3 的 {audit['base_molecules_compared']} 个可比结构坐标最大绝对差为 {audit['base_max_A']:.3g} Å，历史 Vina 两项均值均复现。独立按口袋索引重算的三组通过率差区间与主表一致。四个冻结模块在训练前后参数哈希相同。详见 [复核结果](FINAL_AUDIT.json)、[冻结检查](FROZEN_AFTER.json) 和 [原始指标](METRICS.json)。\n")
    put(f"最终精简检查点 SHA-256 为 `{choice2['best_sha']}`。专训检查点、原始轨迹、优化器状态和逐槽结构保存在 `$CACHE/v7_1a_linker_dir_v2/`。")
    return '\n'.join(text)+'\n'

def run():
    require(done(2) and not (R/'STOP.json').exists(),'stage order')
    require(read('PAIRED_GPU_DONE.json')['sha']==sha(R/'TASKS.jsonl') and read('SCORING.json')['sha256']==sha(R/'SCORE_DETAILS.jsonl.gz'),'artifacts')
    doc,ci=compute()
    s1,s2=[lines(R/f'STAGE{k}_VAL.jsonl') for k in [1,2]]
    require([v['step'] for v in s1]==list(range(2000,16001,2000)) and [v['step'] for v in s2]==list(range(0,8001,1000)),'validation schedule')
    for name,svg in [('LEARNING.svg',learning(s1,s2)),('PAIRED_EFFECTS.svg',compare(ci))]:
        ET.fromstring(svg)
        write(name,svg)
    from audit7 import verify
    verify()
    args=[read(f) for f in ['STAGE2_DAGGER_AUDIT.json','STAGE1_DONE.json','STAGE2_DONE.json','UNIT_TESTS.json','SCORING.json']]
    write('REPORT_V7_1A_LINKER_DIR_ZH.md',render(doc,ci,s1,s2,*args,audit=read('FINAL_AUDIT.json')))
    require(sha(S2)==args[2]['best_sha'] and sha(S1)==args[1]['best_sha'],'checkpoint integrity')
    require(read('FROZEN_AFTER.json')['before']==read('FROZEN_AFTER.json')['after'],'frozen check')
    for path,h in read('INPUT_LOCK.json').items():require(sha(Path(os.path.expandvars(path)))==h,'input drift '+path)
    shutil.copyfile(S2,R/S2.name)
    require(sha(R/S2.name)==sha(S2),'compact export')
    mark(3,rows=270,bootstrap=2000,report='REPORT_V7_1A_LINKER_DIR_ZH.md')
if __name__=='__main__' and not done(3):
    try:run()
    except (RedLine,FloatingPointError) as e:
        stop(3,e)
        raise
    except Exception as e:
        incident(3,e)
        raise
