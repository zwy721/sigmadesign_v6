"""Summarize the verified run. Publish digests only for local datasets."""
from shared import *
import ast,subprocess

def role(p):
    if p.parent.name=='aborted':return 'aborted'
    if p.suffix=='.sqlite':return 'dataset'
    if p.name=='bodies_bare_geom_union.pt':return 'bank'
    if p.name=='bodies_bare_geom_support2.pt':return 'ablation'
    if p.name.endswith('exceptions.pkl'):return 'diagnostics'
    if p.suffix=='.partitions':return 'intermediate'
    return 'index'

def manifest():
    files=[]
    for p in sorted(H.rglob('*')):
        if p.is_file():
            assert not p.is_symlink() and p.suffix not in ('.partial','.tmp')
            files.append(dict(role=role(p),path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p)))
    assert sum(v['role']=='dataset' for v in files)==4
    meta=dict(root=str(H.resolve()),files=files,training_databases_bytes=sum(v['bytes'] for v in files if v['role']=='dataset'))
    save('LOCAL_CACHE_MANIFEST.json',meta)
    return meta

def md(header,data):
    def row(vals):return '|'+'|'.join(str(v) for v in vals)+'|'
    return '\n'.join([row(header),row(['---']*len(header))]+[row(a) for a in data])
def show(x):return f'{x:,}'
def pair(x,y):return show(x)+' → '+show(y)
def prop(a,b):return f'{a:,}/{b:,}（{100*a/b:.2f}%）'
def byN(b):return ' / '.join(show(b.get(k,0)) for k in ['1','2-3','4-6','7+'])

def main():
    a=read(Q/'GEOM_PORT_EXPANSION_AUDIT.json')
    idx=read(Q/'CACHE_INDEX_SUMMARY.json')
    u=read(Q/'DATA_UNIT_TESTS.json');full=u['full_readback']
    assert u['passed'] and u['training_steps']==0 and u['cuda_visible_devices']==''
    assert full['rows']==sum(z['records'] for v in idx['caches'].values() for z in v.values())
    assert all(x['layout_assign_passed']==50 for k,x in u['samples'].items() if 'linker' in k)
    local=manifest()
    files=local['files']
    byname={Path(f['path']).name:f for f in files}
    for variant,filename in [('support3','bodies_bare_geom_union.pt'),('support2','bodies_bare_geom_support2.pt')]:
        assert byname[filename]['sha256']==a[variant]['sha256']
    banks=[]
    for arm,title in [('old','v6-2a'),('support2','方向 ≥2'),('support3','**方向 ≥3**')]:
        t=a[arm];z=t['static_official']
        assert t['bodies']==2184
        banks.append([title,*[show(t[k]) for k in ['sites','directions','patterns','max_directions','max_patterns']],
            *[f"{z[p]['trees']}/{z[p]['total']}" for p in ['unlocked','subset']],
            show(z['max_options']),f"{z['total_layout_s']:.3f} / {z['max_layout_s']:.3f}"])
    table1=md(['模板','锚点','方向','模式','单核最多方向','单核最多模式','树①','树②','最大选项数','49 例总计 / 最慢（秒）'],banks)
    sizes=[]
    for name,split in idx['caches'].items():
        for s,x in split.items():
            sizes.append([name+' '+s,show(x['records']),show(x['parents']),show(x['scaffolds']),byN(x['band']),
                          ' / '.join(show(x['labels'][k]) for k in LABELS[1:])])
    table2=md(['缓存与划分','记录','分子行或父体','唯一骨架','N=1 / 2–3 / 4–6 / 7+','F / Cl / CH₃ / OH / NH₂'],sizes)
    links=[]
    for name,split in idx['coverage'].items():
        for s,x in split.items():
            y=x['overall']
            links.append([name.upper()+' '+s,prop(y['old']['static_parents']['n'],y['parents'])+' → '+prop(y['s3']['static_parents']['n'],y['parents']),
                          pair(y['old']['usable']['n'],y['s3']['usable']['n']),show(y['s2']['usable']['n']),
                          *[pair(x['strata'][k]['old']['usable']['n'],x['strata'][k]['s3']['usable']['n']) for k in ('2-3','4-6','7+')]])
    table3=md(['来源','静态树可达 / 全部分子行或父体','可用记录','方向 ≥2 对照','N=2–3','4–6','7+'],links)
    details=md(['用途','本地绝对路径','字节','SHA256'],[[d['role'],'`'+d['path']+'`',show(d['bytes']),'`'+d['sha256']+'`'] for d in files])
    mx=full['max_linker_replayed_rmsd_A']
    assert [x[2] for x in links]==['68,533 → 137,260','1,235 → 2,409','77,224 → 77,279','5,189 → 5,197']
    report=f"""# v6-2b｜GEOM 单键端口补全与双任务缓存

**建议 v6-2c 使用方向支持度 ≥3、联合模式 ≥2 的主库。** GEOM 可训连接分子从 68,533 增至 137,260，净增 68,727。独立验证从 1,235 增至 2,409。CrossDocked（CD）训练仅增 55 对，官方两组共新增 2 棵可达参考树。本轮全程 CPU，`CUDA_VISIBLE_DEVICES=""`，训练步数为 0。静态可达只衡量参考连接能否表达。

## 端口与官方静态检查

{table1}

- 只用清洗后的 GEOM train，137,354 个全命中、全单键、各片段拟合 ≤0.35 Å 的多片段分子提供观测。2,852,678 种对齐中，M2 拒绝 91,657，另有 45,331 个替代映射超过 0.35 Å，接受 2,715,690。2,348 个片段实例没有可用映射。
- 聚类半径 0.20 Å，同一训练行内同一片段的对称副本不重复投票。主库新增 12,399 个方向、44,452 个有观测支持的模式及 1,813 个单方向投影。苯环模式 3,760 → 10,668，方向 394 → 548。2,184 个裸核条目、旧几何、原子序和旧模式全部保留，方向重编号见本地映射表。新增低于 1.60 Å 的 1–3 接触为 **0**。920 继承的 4 处仅留档，加载时隔离，启用 2,183 项。
- ① 缺库组单片段 ID 8 仅计耗时。其余 6 例中 ID 3、88 可达，0、72 仍缺边，7、41 有边但不能组成合法参考树。② 42 例中 ID 32、70 新增可达，无回退。最大选项数增至原来的 {a['support3']['static_official']['max_options']/a['old']['static_official']['max_options']:.2f} 倍，总布局耗时增加 {100*(a['support3']['static_official']['total_layout_s']/a['old']['static_official']['total_layout_s']-1):.1f}%。本次逐例构图未出现耗时失控，未测完整采样或训练负载。[逐例记录](official_49_static.csv) · [逐核增长](bank_growth.csv)

## 清洗、可达与训练规模

GEOM 首构象经 RemoveHs、元素/连通性/重原子及可逆切分检查。train 243,480 行留 227,071 行（224,033 个 InChIKey-14），val 30,434 行用种子 620230 选出 4,000 个独立分子。命中 CD 官方 100 或验证 512 父体而排除的行分别为 train 14,092、val 1,773。两份留存集对两组保留集的去手性 SMILES、InChIKey-14、去手性 Murcko **12 项交集均为 0**。GEOM 测试文件未打开，仅沿用探针哈希。

GEOM 内部 train/val 的 SMILES、InChIKey-14 交集均为 0。共享 2,862 个骨架，覆盖 3,211 个验证分子，严格未见 789 个。明细存于 `geom_split_overlap.csv`。按任务过滤后修饰、连接各有 788、379 个严格未见验证分子。

{table3}

箭头表示 v6-2a → 主库。静态树统计全片段命中且多片段单键树可分配的分子，分母含单片段。可训连接还要求 2 ≤ N ≤ 12，**同一原子映射**同时满足参考树和最大拟合 RMSD ≤0.50 Å。两条件分别成立却无共同映射的 GEOM 训练/验证 58/1 行、CD 训练/验证 13/0 对已剔除。方向 ≥2 档仅多保留 GEOM 训练 924 条、验证 17 条，代价为多 3,194 个方向和 2,975 个模式。[分层统计](coverage_by_N.csv)

{table2}

- 修饰数按有效方向计。连接行列出对应原分子的修饰频次，连接输入图仅含片段内部键。GEOM 验证中 8 条没有开放位点，故修饰验证为 3,992 条。train 权重为 `min(1, K / 同骨架记录数)`，修饰 K=15，连接 K=5，验证等权。
- CD 复用原 7,600 / 512 父体。修饰验证按 [掩码](cd_val_masks.csv) 分为已见 266 父体（2,960 对）与严格未见 246 父体（2,640 对）。父体 1124 的 17 对仅保留观测配体用于修饰验证，已标记隔离。3 个训练父体的 5 对六配位硫无法用二价硫封端，另有 3 条 GEOM 未知核封端异常。均通过整分子可逆检查，仅入修饰库。其他排除数见 [扫描审计](SCAN_AUDIT.json)。

## 验收与下一步

已[逐条回读](DATA_UNIT_TESTS.json)  {full['rows']:,} 条记录，手性第 10 维非零、非有限值、占用位点标签违规、连接库含 920 均为 0。全清 ChiralTag 后建图，修饰统一用 directions_v2。连接位姿回算最大 RMSD 为 GEOM {mx['geom_linker']:.6f} Å、CD {mx['cd_linker_bare']:.6f} Å。{full['unique_cd_pockets']:,} 个 CD 口袋引用均可解析。另抽检 500 + 500 + 200 + 200 条，GEOM 和 CD 的布局与参考树 assign 各通过 50/50。

**v6-2c 建议** 用主库开展无口袋预训练，连接头按片段数和候选规模分批，对称等价端点共同计分。分别报告未见骨架与全验证集。CD 修饰沿用 v6-1a 全清严格未见 AP 0.7604 作为历史参照，后续单独检验迁移收益。官方 49 例继续只作静态诊断。

## 本地文件

四个 SQLite 合计 {local['training_databases_bytes']:,} 字节。主库为 `bodies_bare_geom_union.pt`。[读取与重建](REPLAY_ZH.md) · [机器可读清单](LOCAL_CACHE_MANIFEST.json) · [索引汇总](CACHE_INDEX_SUMMARY.json)

<details>
<summary>全部本地文件的绝对路径、大小与 SHA256</summary>

`aborted` 为首次遇到六配位硫时隔离的未完成数据库，仅留现场。加载器仅读取四个 `dataset` 文件。中间切分保留原始化学信息，训练使用已清除手性标签的图。

{details}

</details>
"""
    save('REPORT_V6_2B_ZH.md',report)
    subprocess.run(['bash','-n',str(Q/'run.sh')],check=True)
    paths=[]
    for p in sorted(Q.rglob('*')):
        rel=p.relative_to(Q)
        if set(rel.parts)&{'tmp','cache','logs','__pycache__'} or p.name=='ARTIFACTS.sha256' or not p.is_file():continue
        assert p.stat().st_size<1000000 and (p.suffix in {'.md','.json','.csv','.py','.sh'} or p.name=='.gitignore')
        if p.suffix=='.py':ast.parse(p.read_text())
        if p.suffix=='.json':json.dumps(read(p),allow_nan=False)
        if p.suffix=='.csv':
            data=rows(p)
            assert data and all(None not in r and None not in r.values() for r in data)
        paths.append(f'{sha(p)}  {rel}\n')
    save('ARTIFACTS.sha256',''.join(paths))
    stamp('verified',len(paths),'published files and',len(files),'local files')
if __name__=='__main__':main()
