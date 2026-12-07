# 910C 双 Batch 补丁

当前新增版本 **V5.2：整批投影与 KV/Q 准备**。源码和测试位于 [sfa-ring-910c-v5.2](sfa-ring-910c-v5.2/)，安装包为 [910C_整批投影与KVQ准备_双Batch_V5.2补丁.zip](910C_整批投影与KVQ准备_双Batch_V5.2补丁.zip)。

执行顺序：整批投影/Indexer 准备 → Indexer B0 → Indexer B1 → **整批 Attention KV/Q 准备** → SFA B0 → SFA B1 → 输出拼接 → 整批 V/O。

910C K/weights 融合投影整批只执行一次，QKV_a、Q Norm、Indexer Q 也为整批一次。保留原均分切点、真实 W8A8、TP8/DP2、完整 Indexer 和最近 2K 环形 KV，不移植 910B demo 的 dummy 权重与固定前 2K 缓存。

详细变更和从 V5/V5.1 升级的恢复步骤见 [V5.2 说明](sfa-ring-910c-v5.2/V5.2_整批准备说明.md)。已有安装必须先停止全部 worker，按说明恢复旧安装，再安装新包并重新捕获图。旧 V5/V5.1 文件保留为历史版本，根目录旧安装说明对应 V5.1。

27 项 CPU 测试通过（包含312组 forward/reference 对照），未完成目标 910C NPU、TP/DP 和 ACL graph 实机验收。
