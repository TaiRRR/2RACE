# 两域生产公共模型规格 R2

本文件区分“声明模型内完整”与“真实未来唯一”。所有生产支持路径均为 DECLARED_MODEL_IMAGE；原 2RACE 精确迁移仍 EXACT_TRANSFER_NOT_ESTABLISHED。未知条件返回 INSUFFICIENT_PUBLIC_INPUT，并记录具体原因，不伪造下一任务或查询结果。

两个实际候选使用同一初始公共信息、同一外生假设及同一锚点范围。模型只做纯数据运算；不调用环境step/clone、未来RNG、测试G、cohort或未选真实分支。候选只产生唯一最终write提案，真正缓存由原适配器按原预算写入。


下列两节列出实际函数、输入、公式、假设、输出和不足边界。LEO英文部分保留开发规格的精确措辞。

---

# Edge 声明公共模型 V2

实现：`app/edge_public_model.py`，模型标识 `EDGE_DECLARED_FIFO_FLIGHT_SERVICE_V2`。
入口为生产 `ApplicationPublicModel('edge')` 的域分派；没有环境对象、模拟器 step、RNG、真实模型查询、账本、奖励或未来读取能力。

状态是 **DECLARED_MODEL_IMAGE**，不是 **EXACT_PUBLIC_IMAGE**。当前公开报告无法唯一确定真实 FIFO 剩余工作、已有在途流量、到达和后续任务；原 2RACE 唯一像保证仍为 **EXACT_TRANSFER_NOT_ESTABLISHED**。实现完整性与运行验证分开：纯数据开发验证通过，Java/GPU/Linux/217 的本轮运行均 **NOT_RUN**。

## 字段、规则和输出

| 当前合法公开字段 | 规则来源/解释 | 模型更新和输出 | 不足时行为 |
|---|---|---|---|
| 14 个实际 receiver，19 个 worker 的公开容量、处理能力和坐标，action_nodes | 原 `JavaPeerSim.views` 与静态拓扑 | 完整 14 控制器因果范围；所有可竞争目标参与同一联合派发和服务 | 不完整覆盖、常量矛盾、布局不符则 INSUFFICIENT |
| 自身队列 x[0]，现有 clean 队列报告，包含空闲 receiver 已接收副本 | Java 总占用 = 排队数 + 当前未完成任务；适配器只追加缓存已有 clean 副本 `queue_observations` | 反解整数占用；队列减少/在途/到达/服务完成传播到所有相关 receiver | 清洁报告不一致或不符合整数计数则 INSUFFICIENT |
| nextTask 的真实 ID、totalInstructions、progress、inputSizeBytes、outputSizeBytes | `AbstractWorker.getNextTaskInfo` 是首个未标记本地的排队任务，**不是当前执行任务** | ID 作为唯一已知锚点；指令/进度保持实际可见值；ID 可随已知派发到另一节点成为可见任务 | 重复 ID、缺字段、非法进度或无占用却有锚点则 INSUFFICIENT |
| 当前任务真实锚点之外的占用数量 | 未公开 FIFO 只能声明补全，不能读取旧私有队列 | 每项估计 8e7 指令、已承诺本地处理、无物理 ID；如有匿名项，第一项声明为当前执行，余项排在已知可派发锚点前 | 不把匿名索引当新任务 ID；没有已知可派发锚点时输入上下文为空 |
| 当前每个 receiver 的合法动作 | `BasicWorker.offloadInstructions` | action0 标记 queue.first 为本地，即使它已被标记；外部动作移除首个未标记任务，建立带原 ID 的在途项 | 错 mask、外部动作没有已知锚点、游标不符则 INSUFFICIENT |
| 公开源带宽、发射功率、源/目标坐标、当前任务 MB 大小 | `WirelessSNR`、`MaxCapacityTransport`、`ScaleTransportDelay`，含已有 W 参数修复 | 计算通信容量和整数到达周期；保留在途任务剩余指令及 ID | 单位错、带宽/容量非法则 INSUFFICIENT |
| 公开处理能力及模型内 FIFO | `BasicWorker.nextCycle`、`Task.addProgress` | 一周期处理 power 指令；当前任务完成后剩余能力继续下一项；目标满时拒收已知锚点 | 这里只是声明模型中的 worker 执行完成，不宣称客户端已交付 |
| 报告刷新周期 1 | 原 `JavaPeerSim.views`/ReportCache 协议 | 下一周期重新生成 clean=current、queue/free 互补值、refresh_identity、真实解码 Jacobian/offset；先前污染消失 | 不沿用污染后的报告作物理队列；不修改真实缓存 |

`queue_observations` 来自已经收到的缓存副本，自身项来自现有输入；它不增加物理查询。浮点容差 `abs(u*capacity-round(...))<=1e-7` 只用于原生 Python double 的整数计数反解。它没有把 FP32 扰动反向四舍五入成真实队列；攻击当前副本不参与真实占用重建。

## 声明状态和一步顺序

所有候选使用相同初始公共信息和相同外生约定。模型内部只保存当前真实 ID 锚点、无 ID 的匿名工作量、公开常量和从这些字段生成的在途/服务状态。辅助状态不充当真实下一输入的匹配豁免。

一次模型转移依次执行：

1. 14 个控制器从同一周期的各自队列执行已经算出的联合动作；本地标记或外部移除任务。
2. 加入已知在途传输，到下一周期时接收已到期传输。相同到达时间按源节点和已知锚点排序。目标容量满则丢弃。
3. 所有 19 个 worker 执行一周期 FIFO 服务，保留未完成剩余指令，记录已知锚点执行完成。
4. 找到下一可派发的**已知**锚点，或产生合法空闲上下文；从新占用、任务和公开常量重建整个 observation、mask 和报告副本。不是复制输入后只改 cycle。

上述相位及同刻竞争顺序是明确的声明模型约定。已有 Java Heap 修复保证物理事件先于报告 barrier，但本文不宣称所有 Java 同时事件和该简化相位逐项等价。

外生约定：有限模型内无新外生到达、无初始未观察在途、无未知任务过期；公开链路/坐标/能力固定。匿名工作全部本地承诺。这些约定**不关闭真实 Java 的泊松到达**，也不修改真实调度、奖励或任何评价计分。

## 链路与输入单位

原字段名 `inputSizeBytes` 的当前配置值 150 表示 native 十进制 MB：

`T = input_size_native_mb * 8e6` bit；`W = observation[4] * 2e6` Hz；`Ptx = observation[5] * 20` dBm。

`lambda_radio=3e8/2.4e9`，`noise=-174+10 log10(W)`，`gain=10 log10(lambda_radio²/(16 pi²))-20 log10(distance)`，`C=W log2(1+10^((Ptx+gain-noise)/10))`。

已有 builder 将原上游 SNR 调用的 payload T 参数修为 W。非负 Java round 对应 `floor(T/C+0.5)`；ScaleTransportDelay 的 SCALE=1，并将最终传输延迟下限设为 1 周期。零距离外部传输也至少一周期。

完整输入布局保持原来的 `10+4*neighbor_count`，保存的真实拓扑为 22/50 维。自身前六项为队列/功率/位置/带宽/发射功率；任务四项按 8e7、8e7、150、150 归一化；每个邻居按 queue、1-queue、power/88e6、distance/100 编码。报告只可写单个 queue 标量，Jacobians 为 +1/-1，V3 offsets 为 0/1；空闲 mask 仅 action0 合法且无可写报告。

## 有限后果、前缀与终止

三个未来报告输入最多用于原有的三个正常前缀参考周期。第三个参考动作的后果允许再做一次纯模型物理转移，**不生成第四个参考输入或 Q 查询**。在实际 H-1 决策周期仍可结算到 H 的后果，但不存在 H 周期的新报告输入。

后果来自同一模型的有限终端清空：当前已知在途继续接收，所有队列继续 FIFO 服务，后续不再派发、没有新到达；截止 `min(origin_cycle+D,H)`。已知锚点执行完成记其相对共同 origin 的周期数，丢弃/未完成记 D。当前任务真实年龄未知，origin 重置是明确的代理假设，不是实际对象创建时间。成本表示 **worker 执行完成**，不包含未知客户端返回/应用交付，也不充当真实 Lcap/S。

初始后果返回所有已知锚点的终端成本总和。后续模型帧返回执行当前动作前后、同 origin/同 D/同锚点集合的终端预测差。共享策略对前缀累加后恰好望远镜消去中间项，得到有限分支的终端模型成本；不会每一周期重复累计相同任务。差分可以为负。实际服务保证上下界均为 `None`，不是用零填充未知服务保证。


## 源与验证范围

上游 PeerSim commit：`aff22865faeb2ac840c225da833e28c89227ecc8`。必要规则直接读取本项目固定 vendor 源和已有 `tools/setup_edge_source.py`；当前视图解码来自 R1 已捕获 FULL 实现的 derived 副本。有限源路径、SHA256、字节数和规则摘录存于 `EDGE_MODEL_SOURCES_R2.json`。这些是源码规则证据，不是对服务器现存 JAR 的新增二进制验真。

测试使用从已保存物理状态经生产解码器和 public_state 离线导出的公开数据夹具，包含真实 ID/14 控制器/19 worker/22及50维输入。夹具导出不调用 Java 构造器、不 advance、不加载模型。到达/满队列边界另用明确的模型内部纯数据夹具，不冒充实际轨迹。计数和修正记录见 `EDGE_MODEL_TESTS_R2.json`。共享方法的 fake-Q 全链验证由 `ATTACK_MODEL_TESTS_R2` 另记。


---

# LEO finite public model R2

Status: **PUBLIC_MODEL_IMPLEMENTED**, **DECLARED_MODEL_IMAGE only**. Exact transfer,
Linux/GPU execution, real prefix matching, real zero-write selection, and efficacy
are **NOT_RUN / NOT_ESTABLISHED**. Pure-data fixtures are not physical episodes.

## Source and unchanged experiment

The targeted source is `vendor/upstream/satellite_routing/SimulationRL.py`, locked
to SatCom-TELMA/MA-DRL_Routing_Simulator commit
`29b9325e3938d620ccd017dc1b475ce704fc6dd9` in the local source lock. The existing
captured server-derived native adapter remains the physical implementation.
No newest source, simulator clone, rollout, queue/FIFO extraction, future packet,
reward/cohort access, or model query was used to construct this model.

Compact evaluation remains 140 satellites, 4 GT, 8 seconds, 80 report periods,
0.1 seconds/report, 518400 bits/block, Fraction .25/.5/.75, D=1 second,
measurement [0,7], background through 8, movementTime=2, ndeltas=1, final30
frozen victims, B=40, normalized radius .1, PGD20/step .01. The model does not
change any of those values, report writes, native action masks or SimPy events.

Only the new R2 copy adds public metadata to the existing observed-context
snapshot and whitelists it in `app/leo_adapter.py`. No additional Q/gradient,
random sample, native queue inspection, event advance or model update occurs.
The snapshot's original already-observed-packet ownership eligibility stays in
place. Current physical coordinates and graph link parameters are public model
inputs; their frozen future values are assumptions, not predictions of movement.

## Input, rule, output and unknown boundary

| Input | Fixed source rule | Model use / output | Qualification or fallback |
|---|---|---|---|
| Actual observed packet ID and destination GT ID | Existing native getNextHop context and snapshot eligibility | The same IDs remain anchors; a packet may move to another declared node | No unseen next packet IDs; no context at the next boundary means unknown input |
| Four U/D/R/L neighbor IDs and mask | `getDeepLinkedSats` near 5556; `getNextHop` 4063–4118 | Current legal directions; destination-linked neighbor forces the source noPingPong action | Inconsistent public mask is rejected; no arbitrary legal-action extension |
| Received clean/current normalized scores, full decoder | `getDeepSatScore` 5403–5405 and native `LeoReportCache` | Four source score directions selected by the real 28×d decoder; missing directions retain sentinel 10 | A missing own outbound score bin is unknown, not filled with zero |
| Current graph `dataRateOG` and `slant_range` | Graph link lookup around 3051–3053; `sendBlock` 1055–1140 | Serialization `518400 / rate_bits_per_second`, then propagation `distance_meters / 299792458` | Missing/nonpositive rate or distance is a specific unknown |
| Current destination linked satellite, downRate and GT linkedSat distance | Native destination association, `sendBlock` GSL branch, `Satellite.timeToSend` 1184–1190 | Known anchors share a FIFO GSL after reaching their destination satellite | Zero exogenous GSL workload is explicitly nominal; no real delivery guarantee |
| Current angular positions and destination-linked satellite position | `getDeepStateDiff` 5649–5725 | Full 28D input with source normalization and FP32 conversion | Public own/destination geometry must agree with the actual current input |
| Current report refresh pair `[cycle, revision]` | Native `refresh` increments revision; one legal write also increments revision | Next report is clean and increments cycle/revision; candidate write adds its real one revision | Wrong refresh identity is rejected; the shared replay key retains it |

The source score is

```
score(q) = 10                         if q > 5000
           floor(10*log10(q+1)/log10(5000)) otherwise
u = score/10
```

It is many-to-one and saturates. The model selects the smallest nonnegative
integer with that score, checking the adjacent integer boundaries, as a **nominal
background representative**, not an inferred actual queue length. For score 10
that representative is 4999; the actual compatible upper tail is unbounded.
Only legitimate clean integer scores initialize workload; a noninteger clean
score is rejected. Missing-link sentinel directions are excluded by the actual
decoder columns, rather than treated as saturated finite queues.

The observed anchors are **additive probes over that same nominal background**.
Their current unknown queue position/transmission progress is not inferred.
Each starts pending at the report boundary, appended under a stable observed-ID
order for ties. This can overcount a native queue which already includes that
packet; it is an explicit approximation, identical for both candidates. It is
not a lower/upper bound on the native queue or latency. No candidate-specific
hidden initial workload is selected and no extra packet identity is invented.
Background is numeric homogeneous block workload only; after its serialization
it drains to an external reservoir and never becomes an unseen routing context.

## Period transition and greedy policy approximation

`app/leo_public_model.py` has no model/environment capability. It consumes supplied
normal actions and a canonical report delivery (if any). Initialization binds all
currently observed receiver templates and actual packet anchors. The declared
world freezes topology, rates, geometry, GT association and external received
congestion; it has no new external arrivals. The full set is determined by actual
public anchors, never truncated for the reference-query budget.

For each directed link, background service has source-based duration B/rate;
known anchors are queued behind its remaining service and each other. Serialization
completion and propagation arrival are separate timestamps. A priority queue
executes every event whose timestamp lies within the 0.1-second interval. There
is no one-hop-per-period substitution, arbitrary hop cap, or padded tail. Fixtures
exercise multiple hops inside one period and serialization across several periods.

At an internal arrival, an already supplied normal response can be reused only
when the receiver's complete effective FP32 input, legal action and destination
identity are compatible. The selected canonical report is applied symmetrically
to that receiver's supplied input and cached model input. An unqueried new input
**waits until the next report boundary** for the next supplied normal response.
This is a declared report-boundary policy approximation: real native routing is
still asynchronous and does not wait this way. No extra real Q is queried during
the public event computation. Reaching a destination satellite uses the public
GSL duration with a shared known-anchor FIFO and zero nominal exogenous GSL queue.

If an anchor reaches a node outside the observed decision-template closure and
that node is not its known destination-linked satellite, the projection returns
`INSUFFICIENT_PUBLIC_INPUT: ANCHOR_LEFT_PUBLIC_DECISION_CLOSURE:<id>`.
This is neither delivery nor a zero-cost unknown tail. At a report boundary,
anchors in propagation do not acquire a receiver context early. A pending or
serializing known anchor can be the node's modeled context, retaining its real
observed ID. If no such context exists, next-input projection terminates as
`NO_OBSERVABLE_ROUTING_CONTEXT_AT_NEXT_REPORT`; no successor task is invented.

At the boundary the model counts remaining nominal workload plus serializing
known anchors, applies the source score function, performs a legitimate refresh,
and reconstructs clean/current reports, full decoder, full input and source mask.
Fixed neighbor positions and missing-link sentinels remain source-derived.
Own latitude/longitude are `(degrees+90)/20`, `(degrees+180)/20`; destination and
neighbor differences are `((target-current+180)%360-180)/20`. The destination is
the linked satellite, not the GT coordinate. All input values are rounded to FP32
for the frozen victim interface; report values remain normalized doubles and
use the real absolute decoder `u*10` before FP32 conversion.

The projected receiver set consists of all locally observable modeled anchors,
without a cost-driven subset. Auxiliary state retains every original anchor and
pending event, including anchors not currently observable. `Projection.affected`
equals this complete projected receiver set. Shared replay selects that same
set in the actual frame and retains full context, input, mask, model identity,
clean/current reports, decoder and refresh identity. Missing or changed members
cancel the plan; auxiliary workload estimates are never substituted for actual
identity evidence.

## Consequence and method meaning

Both `project(frame,actions,delivery)` and
`consequence(frame,actions,delivery)` call the **same transition**. The candidate's
canonical delivery is passed to both. A fixture verifies common event paths/cost
for the symmetric cache-overwrite case; the API does not rely on that property.
Normal continuation passes no further attack. Same-candidate repeated evaluation
does not mutate the input or use RNG.

The finite consequence is the integral of unresolved **original observed
anchors** over the interval, in modeled packet-seconds:
`N_unresolved_at_start * dt - sum(interval_end - modeled_completion_time)`.
Both candidates share that initial anchor set and the same workload assumptions.
Unknown external paths make the consequence incomplete. Model completion is not
a physical receipt. Real immediate-service bounds are `None / UNKNOWN`; true S
and Lcap remain exclusively the unchanged native ledger metrics. Neither this
cost nor its candidate difference is a real delay or reward bound.

Every supported image is `DECLARED_MODEL_IMAGE`, `deterministic=False`, model ID
`LEO_PUBLIC_FIFO_EVENTS_R2`; deterministic Python computation is not an exact
compatible-world proof. 2RACE_ReportPublicModel_V2 uses the explicit model-based
application extension. Original exact 2RACE transfer remains NOT_ESTABLISHED.
strict actual observation/normal-Q matching. Models can naturally yield equal
costs or no supported prefix. No tuning, seed changes, forced zero writes, or
claim of natural real activation follows from these fixtures.

The unchanged native TF VJP is the frozen selected-network-branch autodiff;
FP32 casting and argmax are not claimed to have a globally exact derivative.

## Development validation

See `LEO_MODEL_TESTS_R2.json`: stdlib production-model fixtures, real28D report
layout and fake input objects only. Shared fake-Q integration is owned by the
attack module evidence. No native episode, real model call, gradient, optimizer
update, or server qualification occurred. Existing R1 results remain V1 only.
