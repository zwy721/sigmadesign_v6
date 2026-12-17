from .common import *
def report(status,reason='',result=None):
    g=read(A/'GATE0.json')
    c=read(A/'coverage.json')
    split=read(T/'SPLIT_AUDIT.json') if (T/'SPLIT_AUDIT.json').exists() else None
    test=read(T/'UNIT_TESTS.json') if (T/'UNIT_TESTS.json').exists() else None
    txt=f"""# SigmaDesign 过夜复核 · {status}

更新于 {now()}。{reason}

## 1　v5 可以准备组会

终版 M2_OPEN_W1_TRIG 在开发集通过 282/384，Pass@3 为 113/128（估算 562.93 s）。留出集通过 502/768，Pass@3 为 216/256（实测 1,211.54 s）。官方多片段通过 161/219，Pass@3 为 62/73（286.20 s）。另有 4 个单片段全部通过，23 例缺库。按全 100 例保守计算 Pass@3 为 66/100。双未见通过 26/51、Pass@3 为 11/17，未显示优于历史 OPEN_TRIG。留出父体曾参与 C0 训练。详见 [交接记录](MEMORY_V5_TO_V6.md)。

## 2　v6-0 通过

[审计](runs/v6_0_audit/V6_0_AUDIT_ZH.md)锁定 H、F、Cl、CH3、OH、NH2 六类。保留全部 =O，双方向 sp³ 独立标注。多变体环还原 {g['multi']['passed']}/{g['multi']['checked']}（{g['rate']:.3%}），端口互斥 100%。23 例中 {c['all_core_ids_present']} 例具有全部核心，严格词表静态补足 {c['v6_1_static_match']} 例。

## 3　v6-1 修饰头

"""
    if split:
        tr=split['train'];v=split['val_unseen_parents']
        txt+=f"训练 {tr['parents']:,} 个父体、{tr['pairs']:,} 对，验证 {v['parents']} 个父体、{v['pairs']:,} 对。排除测试父体 {split['excluded_pairs']['official_test_parent']:,} 对，三组父体两两交集为零。\n\n"
    if test:
        txt+=f"开训前检查为 {'通过' if test['passed'] else '未通过'}。SE(3) 和拼批最大绝对误差为 {test.get('se3')} 和 {test.get('batch')}，编码器有梯度参数数为 {test.get('frozen_gradients')}。\n\n"
    if not result:
        txt+="尚无完整 A/B/C 验收结果。[运行状态](runs/v6_1_decoration/LIVE_PROGRESS.md)与 [GPU 日志](logs/gpu.log)保留现场。\n\n## 4　建议\n\n先完成修饰头验证，再决定是否进入 v6-2。\n"
    else:
        a,b,h=result['normal'],result['prior'],result['physical']
        txt+=f"最佳权重取第 {result['best_step']:,} 步，训练止于 {result['steps']:,} 步。A 以可替换 H 方向为单位，PR-AUC 采用平均精度，macro-F1 包含 H。\n\n|方法|非 H PR-AUC|非 H F1|macro-F1|Top-1|Top-3|NLL|\n|---|---|---|---|---|---|---|\n"
        for name,v in [('正常口袋',a),('原子类型先验',b),('遮蔽',result['zero']),('跨父体打乱',result['shuffle'])]:
            txt+=f"|{name}|{v['pr_auc']:.4f}|{v['nonH_f1']:.4f}|{v['macro_f1']:.4f}|{v['top1']:.2%}|{v['top3']:.2%}|{v['nll']:.4f}|\n"
        txt+='\n各类精确率 / 召回率 / F1（%）为 '+ '，'.join(f"{k} {v['precision']*100:.1f}/{v['recall']*100:.1f}/{v['f1']*100:.1f}" for k,v in a['classes'].items() if k!='NONE(-H)')+'。\n\n'
        txt+='B 重新计算编码器和解码器，正常减消融的非 H PR-AUC / macro-F1 分别为 '+ '，'.join(f"{label} {100*(a['pr_auc']-result[k]['pr_auc']):+.2f} / {100*(a['macro_f1']-result[k]['macro_f1']):+.2f} 个百分点" for k,label in [('zero','遮蔽'),('shuffle','随机替换')])+'。打乱会产生分布偏移，不能单独证明特定相互作用。\n\n'
        txt+=f"C 随机抽取 200 个独立父体，{h['decorated']} 个产生新修饰。RDKit 合法 {h['valid']}/200（{h['valid']/200:.1%}），全配体与口袋 <1.50 Å 碰撞 {h['protein']}/200（{h['protein']/200:.1%}），分子内非直接成键 <1.60 Å 碰撞 {h['intra']}/200（{h['intra']/200:.1%}）。仅涉及新增原子的两项分别为 {h['new_protein']}/200 和 {h['new_intra']}/200。[配对 SDF](runs/v6_1_decoration/cases/index.csv)共 {h['pairs_exported']} 组。\n\n## 4　结论与下一步\n\n"
        evidence=all(a[m]>result[k][m] for k in ('zero','shuffle') for m in ('pr_auc','macro_f1'))
        gain=a['pr_auc']>b['pr_auc'] and a['macro_f1']>b['macro_f1']
        txt+=('正常口袋在两个消融中均占优，支持模型使用口袋信息。' if evidence else '两个消融未一致显示口袋优势，暂不能确认微环境互补。')
        txt+=('分类和排序均优于先验。' if gain else '分类和排序尚未同时优于先验。')
        if evidence and gain and h['valid']==200 and h['new_intra']==0 and h['new_protein']==0:
            txt+='建议进入 v6-2 Mask-1 小规模试验，保留口袋消融与碰撞监测。'
        else:
            txt+='建议暂缓直接进入 v6-2。'
            if not evidence or not gain:txt+='优先核对方向分辨率，并用同骨架异口袋配对检验口袋依赖。'
            if h['valid']<200 or h['new_intra']+h['new_protein']:txt+='检查新修饰碰撞案例，评估联合位点解码和挂接前空间约束。'
        txt+='\n'
    write(D/'MORNING_REPORT_ZH.md',txt)
