# v6-1a 复核说明

## 只读复核

在本目录执行 `sha256sum -c ARTIFACTS.sha256`。安装 RDKit 后，执行 `python -B code/verify_v6a.py` 可额外复核抽样配对、权重和原化学代码前缀、设备记录、轨迹完整性、门控选择、端口互斥、SDF 和分母。清单覆盖交付文件，日志和推理缓存留在本地。发布副本沿用父体去标识规则，验证骨架表只提供 SHA256 和已见标记。

## 实验依赖与执行顺序

下面记录本次实验顺序。完整重放需要独立工作副本、原始只读归档和可用的物理 GPU 0。发布包不含上游模型、数据、v6-1 的 `cache.pkl`、口袋数据库、v5 工程与本机 `env.sh`。请保留已封存结果，在独立副本运行。

从 v6 根目录开始。环境文件提供 V6、V5、SIGMADESIGN_ROOT、SIGMADESIGN_LIBRARY、SIGMADOCK_CHECKPOINT、CROSSDOCKED_ROOT、CROSSDOCKED_SPLIT、MIRROR（run_205327）、FINAL（run_232038）、PY 变量，禁写 Python 字节码，设 CUDA_DEVICE_ORDER=PCI_BUS_ID、NVIDIA_TF32_OVERRIDE=0、PYTHONHASHSEED=0、CUBLAS_WORKSPACE_CONFIG=:4096:8 和单线程 CPU 数值库。公开副本使用 EXPECTED_GPU_UUID 对照原物理设备。v5 模块依赖冻结的目录相对位置，所有中间件、IGSO3 和输出位于本轮 tmp 内。

```bash
set -euo pipefail
S=runs/v6_1a_geom_and_e2e
bash "$S/validate.sh"
bash "$S/screen.sh"
bash "$S/score_validation.sh"
source "$S/run_env.sh"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$R/code/geometry_checks.py"
bash "$S/assemble.sh"
bash "$S/decorate.sh"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$R/code/scores.py"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$R/code/paired.py"
```

- v5 旧实验固定代号为 `M2_OPEN_W1_TRIG`。组装仅使用 clean M2 和裁剪后的模板。42 例复用同片段数的原始平移、旋转先验，7 例使用同一 v5 先验采样器。首轮和续跑各按 ID、种子顺序每批 4 条，末批允许更小。组批方式与原 73 例不同。v5 对照来自归档 CSV 和 SDF。
- `ASSEMBLY.json` 记录首轮、触发的 W1 及最终选择。部署采纳条件为续跑成功或最小跨片段非键距离严格增大。单片段无跨片段键和最小跨片段非键距离，对应空值。其余空的化学指标表示未生成可评分分子。
- `E2E_TRAJECTORIES.json` 保存获选骨架上的预检前后预测和逐点回退原因。距离取蛋白重原子和全配体非直接成键重原子对。 `TRUE_BARE_CONTROL.json` 每复合物仅评一次真值姿态，每条可评分轨迹匹配自己的真值对照，按轨迹汇总。 `PAIRED_CHEMISTRY.json` 单独比较两种流程均有输出的轨迹。
- `template_mapping.csv` 的 true_tree_assignable 在每个片段保持身份、允许保持手性的对称原子重排时，验证参考端点能否共同满足端口模式与容量。它不使用参考坐标，也不穷举改变切分或片段身份的替代分解。
- `DEEP_AUDIT.json` 中按方向计分，遮蔽保留坐标距离，清手性实验在重新构图前清除全部原子的 ChiralTag。两邻居函数的等价性使用相同精度输入验证。历史词表锁记录的是追加 v2 前的源文件摘要，原审计、生成缓存和训练入口未重跑。
