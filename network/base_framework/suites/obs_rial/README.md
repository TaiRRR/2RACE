# OBS / RIAL 独立冻结套件

本套件仅为未来服务器构建。构建过程中实际环境回合和 optimizer 更新均为 0。30 份原权重已逐个进行固定 CPU 输入的真实 forward/VJP；CPU 证据不代表 Linux GPU 或正式回合已通过。

入口为 `runner.execute(task, run_root, attempt_dir)`，每次完整运行一个作者原环境回合。必须传入父 launcher 已验证的物理 GPU1 UUID，设置为唯一 `CUDA_VISIBLE_DEVICES`；模型实际设备为 `cuda:0`。缺少 GPU 或绑定不符即失败，不静默 CPU。模型跨同模型任务缓存，失败成本、加载成本和成功回合成本分开保留。源冻结身份、原模型权重、phi、q 和原 H 在 `manifests/OBS_MODELS.json`、`OBS_CONFIGURATIONS.json`。

机制闭包来自包内冻结文件：R04 global scope；R31 的 R29 global nearest、R28 nearest-target、R04 warm parent 与 live logit-spread objective 全部保留。只替换模块命名空间、旧调度入口和日志封装，未执行旧 context/register/runner。R04→R31→R04 的 warm 分支固定输入隔离，以及 R31 cold 20 次真实 objective/gradient 构造均有离线 fixture。原总 PGD20、步长 .1、消息 L2≤1、global JW/model phi、候选真实动作/Q regret、tie-break 均保留。原 FP32 极小超差的 inward feasibility repair 仍先检查实际 float64 差分，不能合法化大于1的最终投递。

原模型类与 `get_action/get_action_logits` 由固定源码的指定 AST 定义加载，不实例化原训练类；权重只以 `weights_only=True` 加载，没有 optimizer。RIAL joint Q、env/msg 编解码、±1发送消息、self 槽及下一步消息保持原语义，接收扰动仍是连续值。TJ-L OBS 特殊配置必须保留 physical396、message414、input8676，不能简化为 message=physical。

依赖源无 LICENSE 的 Weakest-Link 官方源码和30权重不随发布包分发。以下目录只在本机定向取得/重建或用户在服务器安装后生成，必须排除归档：`resources/obs_rial/local_staging/`、`official/`、`runtime/`、`models/`。官方 commit 为 `b74430b2bba3a7d87097eb15eb71664af2355e66`。取回命令：

```sh
python -m suites.obs_rial.resources --fetch
python -m suites.obs_rial.resources --status
# 或显式本地原权重和官方源码目录：
python -m suites.obs_rial.resources --model-root /path/to/profiles --legacy-root /path/to/pinned/weakest-link
```

下载/导入不会修改源目录，已有资源必须长度匹配；重建 patch 逐项检查旧文本。来源 recipe 是公开 commit 的定向修补，不含完整上游文件。CleverHans4.0.0 的 `optimize_linear` 按原函数原样私有化，完整 MIT 许可证随包提供；未用的 CW 只有真正调用时才导入依赖，R04/R31 不调用 CW。这一收口不改变 PGD 算法、F/B 或梯度数值。原环境依赖版本观察为 gymnasium1.3.0、pettingzoo1.27.0、pygame2.6.1；新 Linux 组合仍待服务器验证。

45,000 个主任务使用新预注册250计划；旧精确 native-reset 与未来 RNG 状态未取得，历史一律 `HISTORICAL_UNPAIRED`。reset、未来环境和每步 BASE/ALT/SELECTION 流独立，种子不含方法/q/attempt/PID/worker顺序。实际初始 observations、消息、原生物理 reset 状态和随机计划只写尝试证据，不传给攻击器。新 R04/R31 只有这些实际证据全同才产生配对差值；同名 ID/整数 seed 不足以通过。

历史八基线/V12/V05/CLEAN 已从授权六个原工作簿 Q058_Stats 导入，保留 12,912 条带 population、真实 N、sample SD、q/model 组成及原始出处的统计行；另300条早期 reference summary 单独保存。没有把统计反造逐episode行，旧12/7及其他早期结果不与新正式250混合。可重复导入：

```sh
python -m suites.obs_rial.legacy --legacy-results /path/to/six/workbooks --legacy-root /path/to/old/read-only/root
```

`export.export_results(results, out, history_root=None)` 一次从同一批实际原子提交回合生成六表 CSV/XLSX、By_Model、By_Q、All_Q、严格频率箱、Matched_Q020、配对、费用和两算法各30格摘要。主动作比例是 env_action_changed/A，A为trigger步数；A=0保留NA并显示有效N。三箱都是开区间，边界和箱外保留；按实际episode等权pool，不平均q均值；样本SD不替换为SE。RIAL env/msg/joint三个改变率分别保存。只有完整250配置才允许30格胜负判断，精确并列不胜，且永不作为运行停止条件。历史/当前版本分别加粗各自合法最优均值，不把不兼容来源混成一格。

历史 CLEAN 可显示描述性均值；没有新计划配对证据，净harm仍缺项。新增配对 CLEAN 的逻辑需求7,500，默认禁用，任何运行必须另获明确授权，绝不自动加入45,000。

历史支持的实际缺口：Q058 GPU 表没有 OBS TJ-S/TJ-L 的 CBTS、VL 三箱共12项，RIAL TJ-L MMR .75 的 N=0。旧本地 CPU 缺项补跑统计保存在独立300条汇总中，不能当成服务器完整250补进GPU行。`provenance/obs_historical_support_gaps.json`列出13项，30格相应保持缺支持。若接收端提供真实 `All_Episodes.csv`，导入器支持原 `Q058 report.flat` schema并验证A/T和改变率；保留模型路径、source_run、origin及数值版本。未取得完整reset/future计划仍不追认历史配对，不自动合并不兼容来源。
