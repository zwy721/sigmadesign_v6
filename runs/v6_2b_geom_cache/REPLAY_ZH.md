# v6-2b 复现与读取

## 校验

在本目录执行 `sha256sum -c --quiet ARTIFACTS.sha256` 核对公开副本。二进制文件只存于本机。下列命令在有缓存的主机上执行，核对路径、字节数、SHA256，跳过未用于训练的中止现场。

```bash
export CUDA_VISIBLE_DEVICES=""
python3 -B - <<'PY'
import hashlib,json,pathlib
for x in json.load(open('LOCAL_CACHE_MANIFEST.json'))['files']:
    if x['role']=='aborted':
        continue
    p=pathlib.Path(x['path'])
    assert p.stat().st_size==x['bytes']
    with p.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==x['sha256']
print('OK')
PY
```

## 重建

在独立的研究工作副本中从 v6 根目录运行。依赖本地 env.sh 和 sigmadock 环境、v4/v5、r7.2-port-repaired、固定的 v5 M2 与树分配实现、v6-0 至 probe 的只读输入、原始父体表、已封存的 CD 缓存及 GEOM train/val。公开仓库不分发这些外部输入。用全新的 CACHE_ROOT，可按需设置 JOBS。不要在已经验收的结果目录覆盖运行。

```bash
set -eu
export CUDA_VISIBLE_DEVICES=""
export CACHE_ROOT="/data2/$(id -un)/cache/sigmadesign_v6/v6_2b_replay"
for stage in index scan expand audit cache stats validate full_check report
do
  bash runs/v6_2b_geom_cache/run.sh "$stage"
done
```

index 只索引 train/val 的首构象。scan 将通过过滤的切分写到大盘。expand 只遍历训练分区，生成支持度 2、3 两组及旧方向重编号表。audit 只读静态参考。cache 写出四个数据库，stats 归总。validate 做抽检和分配回放，full_check 独立回读全部样本与模板，report 生成报告及清单。计时、路径、历史异常现场和二进制序列化细节可能随环境变化。首轮遇到的 3 条未知核封端异常已在 shared.partition 直接处理，repair 仅供恢复首轮分区。

## 缓存接口

在已加载本地 env.sh 和 v5 M2 的研究环境中，将本目录 code 加入 PYTHONPATH。下例从 v6 根目录启动，只打开本机已验证的可信文件。数据库 payload 是 zlib 压缩的 Python pickle，不能用于来源不明的文件。

```python
import os,sys
from pathlib import Path
v6=Path(os.environ["V6"])
sys.path.insert(0,str(v6/"runs/v6_2b_geom_cache/code"))
from reader import connect,sample_index,get_example,load_bank,Alternatives
root=Path("/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache")
bank=load_bank(root,v6/"runs/v6_2a_bare_port_union")
db=connect(root,"geom_linker")
sample_id=sample_index(db,"train")[0][0]
r=get_example(db,"train",sample_id)
print(r["keys"],r["weight"],r["fit_max_A"])
print(Alternatives(bank).patterns(r,0,r["chosen_states"][0]))
db.close()
```

- SQLite 的主检索键是 (split,id)，split 为 train 或 val。GEOM 的 id 是源行号，CD 的 id 是原始配对号，parent 为图编号。CD 口袋用 pocket_sha256 关联 v5 的 runs/crossdocked2020/data/train/official.sqlite 与 v6-1 的 additional_pockets.sqlite。GEOM 无口袋。samples 视图给出训练权重与验证 seen_murcko，验证权重为 1。
- 两种修饰缓存都使用全清手性后的 x、edge、attr、裸核 xyz 和 frag。atom 将方向映回裸核原子，tips 是单位方向，side 区分成对方向。只对 active 位置计算损失，port_occupied 和非活跃位均用 -100。full_hit 为片段全命中标志。quarantined 仅标记 CD 验证中 17 对带 920 的原位配体，供保持原验证协议使用。
- 两种连接缓存中的图仅有各片段内部键。keys 给出模板顺序，source_map 将模板局部原子映回观测分子。模板坐标按行计算 `q @ R0[f].T + T0[f]`，xyz 按片段、模板原子序拼接。各片段 fit_rmsd 和 fit_max_A 的单位为 Å。edges 每行依次为片段 f、局部原子 a、片段 g、局部原子 b、局部方向 d_f、d_g。
- legal_states[f] 每行按 edges 顺序给出与 f 相连的方向，末两列为一个包含模式的索引和原子序组号。order_groups 保存组内达标映射。Alternatives.patterns 展开所有包含该组方向的模式。chosen_states 是一组全局可行解。跨端仍需满足 legal_options，不可独立拼选各片段状态。
- 训练时把参考位姿、原子映射、真值边和等价状态用作监督。避免将这些答案、来源标识、数据划分或 Murcko 标签拼入模型特征。始终通过 reader.load_bank 加载主库，自动隔离 920。归档文件保留旧 2,184 项供追溯。
