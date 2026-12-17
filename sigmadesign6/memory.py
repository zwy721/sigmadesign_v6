from .common import *
import subprocess
def tree(base, folders):
    files={str(p.relative_to(base)):sha(p) for directory in folders for p in sorted((base/directory).rglob('*.py'))}
    assert files
    write(D/'logs'/(base.name+'_source.json'),files)
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
review=read(F/'checks/final.json')
assert review['template_patch_exact'] and review['reconstructed_bank_exact'] and review['main_and_old_cache_hash_unchanged']
for folder in (F,M):
    subprocess.run(['sha256sum','--check','--quiet','DELIVERABLES.sha256'],cwd=folder,check=True)
subprocess.run(['sha256sum','--check','--quiet',F/'checks/source.sha256'],cwd=V,check=True)
patch=M/'templates_fix.patch'
tmp=D/'tmp/templates_patched.py'
subprocess.run(['patch','--fuzz=0','--output',tmp,V/'sigmadesign5/templates.py',patch],check=True)
assert sha(tmp)==sha(F/'patch/sigmadesign5/templates.py')==sha(M/'code/templates_fixed.py')
assert sha(F/'bodies_clean.pt')==sha(M/'bodies_clean.pt')==read(F/'checks/bank.json')['pinned']
assets=read(M/'ASSETS.json')['assets']
assert sha(CKPT)==assets[str(CKPT)] and sha(L/'manifest.json')==assets[str(L/'manifest.json')]
assert sha(SPLIT)==read(V/'runs/crossdocked2020/split.json')['sha256']
items=[(J,tree(J,['sigmadesign','upstream/SigmaDock/src'])),(V,tree(V,['sigmadesign5']))]
items.extend((p,sha(p)) for p in [L/'manifest.json',DATA/'index.pkl',SPLIT,CKPT,patch,M/'code/templates_fixed.py',F/'bodies_clean.pt',V/'experiments/2026-12/12/library_label_fix/runs/bodies.pt',F/'DELIVERABLES.sha256',M/'DELIVERABLES.sha256'])
write(D/'logs/assets.json',{str(p):s for p,s in items})
notes=f"""# v5 → v6 交接

封存于 {review['completed']}。复核目录 `{F}`，开发修复目录 `{M}`。两份 DELIVERABLES.sha256 均全量复验通过。原模板使用零模糊补丁输出到 v6 临时目录，结果与 templates_fixed.py 和封存 patch 副本逐字节一致。v6 的 PYTHONPATH 优先加载该副本。旧 bodies.pt 只读。干净库有 3,578 个 body、19,227 个方向。

## 终版 M2_OPEN_W1_TRIG

已知片段组装，固定三个种子。physical 与 success 按轨迹统计，Pass@3 按复合物统计。运行时间按面板计，模型加载除外。

|面板|physical|success|Pass@3|耗时|
|---|---|---|---|---|
"""
arm='M2_OPEN_W1_TRIG'
metrics=rows(F/'checks/dev_summary.csv')+rows(F/'SUMMARY.csv')
for ds,scope,name in [('dev','all','开发'),('holdout','all','留出'),('official','all','官方多片段'),('official','singles','官方单片段'),('official','strict','官方双未见')]:
    r,=[x for x in metrics if (x['dataset'],x['scope'],x['arm'])==(ds,scope,arm)]
    def score(k): return f"{r[k]}/{r['complexes' if k=='pass3' else 'n']} ({float(r[k+'_pct']):.2f}%)"
    time='未单独计时'
    if ds=='dev':time=f"估算 {float(r['seconds']):.2f} s"
    elif scope!='strict':
        perf,=[p for p in rows(F/'PERFORMANCE.csv') if (p['dataset'],p['panel'],p['arm'])==(ds,'singles' if scope=='singles' else 'test',arm)]
        time=f"实测 {float(perf['wall_s']):.2f} s"
    notes+=f"|{name}|{'不适用' if scope=='singles' else score('physical')}|{score('success')}|{score('pass3')}|{time}|\n"
notes+="""
官方 100 例有 73 个多片段、4 个单片段和 23 个缺库（13 缺核心、10 缺变体）。按缺库记失败的覆盖口径，Pass@3 为 66/100，success 为 173/300，支持部分实测合计 297.31 s。双未见是多片段子集，相对 C0 训练父体与去手性 Murcko 骨架定义。相对历史 OPEN_TRIG，双未见 success 同为 26/51，Pass@3 从 12/17 到 11/17。留出 256 个父体曾参与 C0 训练。未审计 SigmaDock 预训练重合。

组会可使用 presentation/SigmaDesign_v5_ZH.pptx，注明组装自检的适用范围，避免解读成活性或真实构象恢复。详见 presentation/LAB_MEETING_SUMMARY_ZH.md、SUMMARY.csv、checks/dev_summary.csv 和 PERFORMANCE.csv。

## 输入与 SHA-256

两个源码目录为按相对路径排序的 Python 文件摘要映射经 json.dumps(sort_keys=True) 后取哈希，明细见 logs/*_source.json。v4 含 sigmadesign 与 upstream/SigmaDock/src，v5 含 sigmadesign5。数据辨识使用 index.pkl 与官方 split 文件，发布库使用包含各文件摘要的 manifest。未将索引值当作整库逐字节摘要。
"""
for p,s in items: notes+=f"\n- `{p}`  \n  `{s}`\n"
assert len(notes.splitlines())<=180
write(D/'MEMORY_V5_TO_V6.md',notes)
print(notes[:1000])
