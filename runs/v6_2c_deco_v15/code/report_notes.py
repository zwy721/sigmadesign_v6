"""Add the subgroup comparison to the completed morning report and recheck its digest."""
from pathlib import Path
from sigmadesign6.common import path,read,write,sha
from subprocess import run

r=path('R')
report=r/'REPORT_V6_2C_DECO_ZH.md'
assert read(r/'STATE.json')['worker_released'] and read(r/'STATE.json')['worker_exit']==0
manifest=r/'ARTIFACTS.sha256'
run(['sha256sum','-c','--quiet',manifest.name],cwd=r,check=True)
res=read(r/'RESULTS.json')
a,b,c=res['A'],res['B'],res['C']
base=res['v61a_clear']
doc=report.read_text()
key='## A　CD 验证与全清基准'
assert doc.count(key)==1
if '## 主要发现' not in doc:
    delta=res['delta_vs_clear']
    lines=[
        '## 主要发现','',
        f"- **CD 全体与严格未见组均低于 v6-1a 全清基准。** 全体 AP 变化 {delta['all']['pr_auc']:+.4f}。按位点分层，sp² 共 {a['sp2']['sites']:,} 个方向，占全体 {a['sp2']['sites']/a['all']['sites']:.1%}，AP 变化 {delta['sp2']['pr_auc']:+.4f}，二邻居 sp³ 的 AP 变化 {delta['sp3_2']['pr_auc']:+.4f}。排除 920 的 17 对后，严格未见 AP 变化 {res['exclude_920']['unseen']['pr_auc']:+.4f}，比较结论不变。",
        f"- **桥头的非氢识别与类别识别表现不同。** 整体 AP 从 {base['sp3_3']['pr_auc']:.4f} 升至 {a['sp3_3']['pr_auc']:.4f}，但六类 macro-F1 从 {base['sp3_3']['macro_f1']:.4f} 降至 {a['sp3_3']['macro_f1']:.4f}。严格未见桥头只有 {a['unseen_sp3_3']['parents']} 个父体，非氢真值仅含 CH₃ 和 OH。历史基准未按已见性再拆桥头，无法据此断言未见桥头也有提升。",
        f"- **口袋消融。** 在严格未见组，移除和打乱口袋的 AP 降幅分别为 {b['null_drop']['unseen']['pr_auc']:.4f} 和 {b['shuffle_drop']['unseen']['pr_auc']:.4f}。本轮同时改变了训练数据、手性处理和口袋策略，不能单凭与历史模型的差值归因于 GEOM 混训。",
        '', '### 按骨架是否已见拆分桥头','',
        '|分组|父体|配对|有效方向|非氢方向|AP|非氢 F1|macro-F1|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,name in [('sp3_3','全部桥头'),('seen_sp3_3','已见'),('unseen_sp3_3','严格未见')]:
        v=a[k]
        lines.append(f"|{name}|{v['parents']}|{v['pairs']}|{v['sites']}|{v['nonH']}|{v['pr_auc']:.5f}|{v['nonH_f1']:.5f}|{v['macro_f1']:.5f}|")
    lines+=['','零支持类别沿用历史评估口径，F1 记 0。各分层的支持数见 [逐类统计](classes.csv)。','']
    doc=doc.replace(key,'\n'.join(lines)+'\n'+key)
    doc+='\n### 本机只读复核\n\n在 v6 根目录运行以下命令可逐步复核训练抽样、学习率、早停、权重、原始预测分类、配对、SDF 和清单。复核使用本机缓存，无需启动训练或推理。\n\n'
    doc+='\x60\x60\x60bash\nsource runs/v6_2c_deco_v15/code/env.sh\n"$PY" -B "$R/code/verify_v15.py"\n\x60\x60\x60\n'
    write(report,doc)
    lines=manifest.read_text().splitlines()
    assert sum(line.split('  ',1)[1]==report.name for line in lines)==1
    write(manifest,'\n'.join(sha(report)+'  '+report.name if line.split('  ',1)[1]==report.name else line for line in lines)+'\n')
run(['sha256sum','-c','--quiet',manifest.name],cwd=r,check=True)
