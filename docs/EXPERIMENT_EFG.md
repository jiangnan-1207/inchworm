# Janus-Pro-1B 全量 GenEval 实验 E、F、G

三组沿用 D 的最多四个高熵位置、每个位置两个非原 token 候选、按窗口平均熵选优和原路径保底。各组沿自己的已选路径继续生成，不加前瞻熵。每组 553 条提示词，每词 4 张，共新增 6,636 张。沿用 D 的种子和评分设置。旧结果只读。

| 组别 | 熵突增分位数 | 接受条件 |
| --- | --- | --- |
| D，已有 | 0.90 | 原窗口平均熵减最优候选平均熵 > 0 |
| E_trigger | q | 降幅 > 0 |
| F_margin | 0.90 | 降幅 > δ |
| G_both | q | 降幅 > δ |

## 先校准，再冻结两个参数

CPU 作业核对旧报告及 D 的 2,212 份轨迹，使用原始窗口和当时已确认的前缀重算突增阈值。E 在 0.91、0.92、0.925、0.93、0.94、0.95 中，选出在旧窗口上保留的触发次数最接近 retry_guard 触发次数的 q。并列取较小值。其余条件不变，窗口不足 12 时使用两条件的交集，满 12 时使用并集。

F 使用 D 的全部触发记录，取使严格通过率最接近 retry_guard 实际修改率的熵降幅门槛 δ，单位为 nat。相等时保留原路径。G 使用同一对参数。校准不使用 GenEval 正误或总分。新路径可能推迟触发或改变后续窗口，不能保证达到目标次数或接受率。校准使用同一基准上的生成记录，应将结果标明为探索性实验。

## 提交

在新代码目录中设置 CONFIG_FILE 指向已有本地配置，ASSETS_ROOT 指向含 benchmarks 的原目录。默认在代码目录的上一级查找 janus_full_policies_20261208 和 janus_experiment_d_20261215，输出到同级的 janus_efg_20261215。可用 EFG_FOUR、EFG_D 和 EFG_ROOT 指定绝对路径。保留旧 merged 目录及其链接指向的 shards。保持提交后的代码与配置不变。

```bash
export EFG_CONCURRENT=8
bash scripts/submit_efg.sh --check-only
bash scripts/submit_efg.sh --submit
bash scripts/submit_efg.sh --status
```

仅在检查通过后执行一次提交。提交记录在输出目录 logs/submissions.txt。三个作业依次为 CPU 校准、共 96 个单卡生成分片、单卡全量评分。只在上游成功后启动下游。默认每组 32 个分片，三组合计最多同时使用 8 张卡。可用 EFG_CPU_PARTITION、EFG_GEN_TIME、EFG_SCORE_TIME 调整资源。失败时先检查 logs 中对应的 .out 和 .err。已有提交记录会阻止重复提交。

## 读取结果

efg_plan.json 保存校准依据与参数。merged/evaluation/efg_comparison.csv 和 efg_comparison.json 汇总旧的四组、D 及新增三组，包含六项得分、GenEval 宏平均、每图触发与修改次数、实际修改窗口数占触发总数的比例、触发时及选中后的窗口平均熵、整图平均熵。纯 backbone 只观测触发，修改率留空。

对比 E−D 和 G−F 查看收紧触发的影响，对比 F−D 和 G−E 查看提高接受门槛的影响。分数差以百分点表示。G−E−F+D 是两因素的交互量。总分差值本身不能证明统计显著性。
