"""Post-lock summaries only. The blind outcomes have no path into model selection."""
from safety import *
import safety as s
import math,csv,io
from collections import Counter
import xml.etree.ElementTree as ET
def p(x):return '—' if x is None else f'{100*x:.1f}%'
def f(x,n=2):return '—' if x is None else f'{x:.{n}f}'
def diff(x,y,rate=False):return f'{(x-y)*100:+.1f} 个百分点' if rate else f'{x-y:+.2f}'
def table(head,rows):
    return '\n'.join(['| '+' | '.join(head.split())+' |','|'+'---|'*len(head.split())]+['| '+' | '.join(map(str,q))+' |' for q in rows])
def curves(selections):
    a=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="680" viewBox="0 0 1120 680" role="img">',
       '<title>M2.6 · 38 例验证集 · 结构和受体表示消融</title>',
       '<rect width="1120" height="680" fill="#f6f8fb"/>',
       '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" font-size="13" fill="#20344c">']
    def text(x,y,t,style=''):a.append(f'<text x="{x}" y="{y}" {style}>{t}</text>')
    text(35,43,'M2.6   /   短肽验证集   ·   500 步间隔，EMA 0.995','font-size="22" font-weight="700"')
    colors=['#156aaf','#b4440b']
    traces=[]
    for i,arm in enumerate(selections):
        rows=[json.loads(q) for q in (R/('VAL_'+arm['arm'].upper()+'.jsonl')).read_text().splitlines()]
        check(len(rows)==16 and min(rows,key=lambda t:t['balanced'])['step']==arm['selected'],'best')
        traces.append(rows)
        text(650+205*i,42,['V3a  结构','V3b  结构 + ESM-2'][i]+'  ·  '+str(arm['selected']),f'fill="{colors[i]}" font-size="15" font-weight="bold"')
    for i,(title,val) in enumerate([('两来源等权 NLL   ↓',lambda v:v['balanced']),('贪心 AAR  (%)   ↑',lambda v:100*v['all38']['greedy']),
                  ('PepBench 8  /  NLL   ↓',lambda v:v['pepbench']['nll']),('ProtFrag 30  /  NLL   ↓',lambda v:v['ProtFrag']['nll'])]):
        xx=30+535*(i%2);yy=75+285*(i//2)
        a.append(f'<rect x="{xx}" y="{yy}" width="520" height="265" rx="14" fill="white" stroke="#d9e2ef"/>')
        text(xx+21,yy+29,title,'font-size="16" font-weight="600"')
        values=[val(q) for group in traces for q in group]
        gap=max(max(values)-min(values),.05)*.1
        lo=min(values)-gap;hi=max(values)+gap
        X=lambda k:xx+65+425*(k-500)/7500
        Y=lambda r:yy+219-159*(r-lo)/(hi-lo)
        for j in range(5):
            v=lo+(hi-lo)*j/4
            a.append(f'<path d="M{X(500)},{Y(v)}h425" stroke="#e0e6ea"/>')
            text(xx+54,Y(v)+4,f(v,1 if i==1 else 2),'text-anchor="end"')
        for k in (500,2000,4000,6000,8000):text(X(k),yy+244,k,'text-anchor="middle"')
        for j,group in enumerate(traces):
            points=' '.join(f"{X(q['step']):.2f},{Y(val(q)):.2f}" for q in group)
            a.append(f'<polyline points="{points}" stroke="{colors[j]}" fill="none" stroke-width="2.5"/>')
            best=min(group,key=lambda v:v['balanced'])
            a.append(f"""<circle cx="{X(best['step'])}" cy="{Y(val(best))}" r="5" fill="{colors[j]}" stroke="white" stroke-width="1.5"/>""")
    text(35,663,'横轴为更新步数。圆点标出各臂按未校准 N→C 均衡 NLL 选出的检查点。')
    a.append('</g></svg>')
    write('CURVES_M26.svg','\n'.join(a)+'\n')
    ET.parse(R/'CURVES_M26.svg')

def report():
    s.PHASE='blind'
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU report')
    lock=read(LOCK);fixed(WEIGHT,lock['sha256'])
    q=read('SUMMARY_M26.json')
    gate=read('GATE0_M26.json')
    inv=q['inverse'];gen=q['generation'];win=q['winner'];alt=q['runnerup']
    curves(q['selection'])
    ci=list(csv.DictReader((R/'PAIRED_CI.csv').open()))
    def interval(panel,pair,metric,scale=1):
        v,=[r for r in ci if (r['panel'],r['contrast'],r['metric'])==(panel,pair,metric)]
        return '［'+', '.join(f(float(v[k])*scale) for k in ['lo95','hi95'])+'］'
    msg=[];add=msg.append
    add('# M2.6 · 残基图逆折叠与固定口袋回放')
    add('**结论**　验证集选中 V3a。它在 LNR 短肽上多恢复了 6 个残基，AAR 的配对区间仍跨零。空口袋生成的三选一几何通过率达到 21/21，但生成序列恢复率和优于原生肽的比例均低于 M2.5，平均原位分数也没有追平晶体肽的 −4.73。')
    a,b,m=[inv['4_6'][k] for k in ['V3a','V3b','M25']]
    def perf(v):return p(v['greedy'])+' / '+f(v['perplexity'])
    add('**结构臂。** LNR 短肽 104 个残基上，M2.5 → V3a 的贪心 AAR / 困惑度为 '+perf(m)+' → '+perf(a)+
        '。全部 48 例为 '+perf(inv['4_12']['M25'])+' → '+perf(inv['4_12']['V3a'])+'。短肽 AAR 配对差的 95% 区间为 '+interval('2B_4_6','V3a-M25','greedy',100)+' 个百分点。')
    add(f"**受体 ESM-2。** V3b 短肽为 {perf(b)}，相对 V3a 的 AAR 变化 {diff(b['greedy'],a['greedy'],True)}，95% 区间 {interval('2B_4_6','V3b-V3a','greedy',100)} 个百分点，困惑度变化 {diff(b['perplexity'],a['perplexity'])}。验证集锁定的胜者为 **{win}**。")
    def result(mode):
        v=gen[win][mode];prev=gen['M25'][mode]
        return (f"{mode} 通过率 {p(v['success'])}，生成 AAR {p(v['aar'])}，Score {f(v['Score'])}，IMP-Score {p(v['IMPScore'])}。"
                f"相对 M2.5 通过率改变 {diff(v['success'],prev['success'],True)}，Score 改变 {diff(v['Score'],prev['Score'])}。"
                f"相对同盒晶体的配对 ΔScore 为 {f(v['deltaScore'])}，95% 区间 {interval('3_'+mode,win+'-native','Score')}。")
    add('**空口袋回放。** '+result('II_NN')+' '+result('Best3_IINN'))
    add('**冻结路径。** 两臂训练前和组装后，948 个主干参数张量、4 个小分子头、短肽提议头均逐张量核对，字节差异为 0。3 个 test_dev 输入的力、标量和小分子头输出最大差为 0.0。本轮未访问 Official 100，不能据此声称已重放其全部槽位。')
    add('## 配对结果如何解读')
    add('在全部 48 例上，V3a 相对 M2.5 的贪心 AAR 差为 +4.64 个百分点，95% 区间 '+interval('2B_4_12','V3a-M25','greedy',100)+'。PPL 差为 −0.76，区间 '+interval('2B_4_12','V3a-M25','perplexity')+'。扩展卷包含短肽主表，不构成独立重复验证。V3b 的贪心 AAR 相对 V3a 下降了 5.74 个百分点，区间 '+interval('2B_4_12','V3b-V3a','greedy',100)+'。')
    add('下表为 21 个口袋的配对差及 95% 区间。通过率、严格通过率、生成 AAR 和 IMP-Score 使用百分点，Score 使用 kcal/mol。')
    def show_ci(mode,pair,metric):
        scale=1 if metric=='Score' else 100
        panel='3_'+mode
        v,=[r for r in ci if (r['panel'],r['contrast'],r['metric'])==(panel,pair,metric)]
        return f(float(v['delta'])*scale)+' '+interval(panel,pair,metric,scale)
    add(table('路径 差值方向 通过率 严格通过率 生成AAR Score IMP-Score',
       [[mode,pair.replace('M25','M2.5').replace('-',' − '),*[show_ci(mode,pair,metric) for metric in ['success','strict','aar','Score','IMPScore']]]
        for mode in ['II_NN','Best3_IINN'] for pair in ['V3a-M25','V3b-V3a']]))
    add('V3a 三选一的严格通过为 18/21，IMP-Score 为 6/21，M2.5 分别为 17/21 和 10/21。V3b 三选一的严格通过为 21/21，但它相对 V3a 的平均 Score 差区间跨零。盲测结果不用于更换胜者。')
    add('## 验证与锁定')
    add(table('臂 步数 原始等权NLL 解码顺序 T 校准等权NLL 贪心AAR Critic阈值 训练分钟',[
       [v['arm'],v['selected'],f(v['options'][0]['raw']['balanced'],4),v['chosen']['order'],f(v['chosen']['T'],4),
         f(v['chosen']['balanced'],4),p(v['chosen']['all38']['greedy']),f(v['chosen']['threshold'],4),f(v['seconds']/60,1)] for v in q['selection']]))
    e=read('ESM2_STATUS.json');r=read('RECEPTORS.json')
    add(f"两臂仅训练残基编辑头，执行相同 8,000 步、每步 16 例。两来源各半，按 5 步一组固定长度和模式比例。每 500 步记录 EMA。先以 PepBench 8 与 ProtFrag 30 的等权全遮盖自由解码 NLL 选步数，再在验证集内比较两种顺序、校准温度。盲测从未参与选模。")
    add(f"ESM-2 650M 只读受体，按原始 PDB 中可观测的链序列映射，未补猜编号缺口。{r['long_chains']} 条长链按口袋中心裁窗。训练和验证覆盖 {e['covered']} 个窗口，原子坐标最大绝对误差 {r['max_abs_A']:.3g} Å。LNR 在决策后独立处理。")
    add('第 500 步首次验证后，写日志时关键字重名。两臂均从第 400 步断点恢复。重跑后的第 500 步样本流摘要、贪心 AAR 均相同，均衡 NLL 最大差约 3.3×10⁻⁶。表中训练分钟按有效训练计时，不含首次重跑与环境准备。详细记录见 RECOVERY.json。')
    add('![验证曲线](CURVES_M26.svg)')
    for group,title in [('4_6','主表 · LNR 4–6 aa'),('7_12','诊断 · LNR 7–12 aa'),('4_12','合并 · LNR 4–12 aa')]:
        v=inv[group]
        add('## '+title)
        add(table('模型 命中/残基 贪心AAR 采样AAR PPL 原始PPL 首位NLL 后续NLL AUROC F1',
             [[k,str(v[k]['hits'])+'/'+str(v[k]['n']),p(v[k]['greedy']),p(v[k]['sampled']),
               *[f(v[k][field],3) for field in ['perplexity','raw_perplexity','first_NLL','rest_NLL','auroc','f1']]]
              for k in ['M1','M2','M25','V3a','V3b'] if k in v]))
    add('首位按实际解码顺序统计。M1 并行预测，首位取链首。M1、M2 归档未做新增温度标定。PPL 依照 M2.5 的贪心自回归前缀计算，采样 AAR 用三粒固定种子平均。长肽不参与生成或模型选择。')
    add('## LNR 21 个空口袋')
    add('每例给定长度，原始几何无松弛。通过要求化学有效且单连通、切口误差小于 0.20 Å、无硬碰及手性翻转，并回收至少一半原生接触残基。严格通过还要求无软碰。Best3 在读入评分和原生接触前锁定，每口袋只保留一个槽，P@3 与多样性不适用。M1 按原始几何和接触字段重算统一通过率，归档缺少三选一所需的风险字段。M2 的 II_NN 三选一为依照相同规则的回顾性统计。')
    for mode in ['II_NN','Best3_IINN','II_A3Pep','Best3_IIA3Pep']:
        add('### '+mode)
        sel=[(k,gen[k][mode]) for k in ['M1','M2','M25','V3a','V3b'] if mode in gen[k]]
        add(table('模型 槽 通过 严格 P@3 拼合 软碰 蛋白硬碰 内硬碰 ω° 翻转 Rama AAR 多样性 新颖 接触',
            [[k,v['n'],*[p(v[z]) for z in ['success','strict','pass3','assembled','soft','hard_prot','hard_intra']],f(v['omega']),
             *[p(v[z]) for z in ['flip','rama','aar','diversity','train_novel','coverage']]] for k,v in sel]))
        add(table('模型 可评分 Score Min ΔScore ΔMin IMP-Score IMP-Min 晶体Score 晶体Min',
            [[k,v['available'],*[f(v[z]) for z in ['Score','Min','deltaScore','deltaMin']],p(v['IMPScore']),p(v['IMPMin']),
              f(v['NativeScore']),f(v['NativeMin'])] for k,v in sel]))
    add('新颖度以实际训练集完整序列为准。Vina 1.2.5 与 Meeko 0.7.1 沿用同一受体哈希和盒子，单位 kcal/mol，越低越好。Δ 为生成减晶体。IMP 是低于对应晶体分数的比例。评分仅属计算代理，不能证明真实亲和力或生物活性。')
    add('## 同口袋双模态')
    add(table('来源 路径 槽 通过 软碰 接触回收 Score Min',[[g,mode,q['cross'][g]['slots'],p(v.get('pass_rate',v.get('success'))),p(v['soft']),
               p(v['coverage']),f(v['Score']),f(v['Min'])] for g in ['LNR','SM'] for mode in ['SM','PEP'] for v in [q['cross'][g][mode]]]))
    add('对齐 60 对同口袋同种子。小分子沿用 M2.5 已验证的 C_A3_D2 归档，短肽用总胜者重新运行 II_NN。两种分子的通过门槛不同。小分子软碰、接触和分数只计成功输出的槽，LNR 24/30，SM 29/30。裁剪小分子口袋的肽通过要求至少一半重原子在受体 4.5 Å 内。六组案例按原顺序取首个有双方输出的种子，坐标保留世界系。')
    null=read('NULL_ESM_CHECK.json')
    check(null['inputs']==10 and all(x['finite'] and x['max_abs']==0 for x in null['results']),'null branch')
    add('跨模态主表使用胜者 V3a。另用 V3b 在 10 个裁剪口袋上做 CPU 单测，统一四残基全遮盖输入，比较无完整链和显式整例关闭 ESM 的首步输出。10/10 有限且差值均为 0.0。这项检查未纳入生成对照。')
    add('## 统计边界')
    add('PAIRED_CI.csv 按完整复合物成对重采样 2,000 次，种子 642011。比例差用 0–1 小数表示。不同模型的 Best3 各自选种后按口袋配对。区间跨零时不足以确定方向。相同训练数据上的一次双臂实验无法估计不同初始化造成的方差。')
    write('REPORT_M26_V3_ZH.md','\n\n'.join(msg).replace('| M25 |','| M2.5 |')+'\n')
if __name__=='__main__':guard(report)
