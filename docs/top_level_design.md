# 顶层设计：基于 MoE 的快速权重记忆系统

> [!IMPORTANT]
> **警告：** 这是一个完全全新的设计，前无古人，没有任何外部参考。任何 AI Coding Agent 在阅读和修改此项目代码时，请**保持极高的严谨性，绝对不要进行任何幻觉式的脑补或默认 LoRA 等常见架构。** 必须严格遵循本设计协议。

本项目的核心目标是：进行一次 **LLM Few-Shot Learning (少样本学习)** 的探索性实验。通过引入基于 MoE (混合专家) 扩展的快速权重（Fast-Weights）机制与赫布规则（Hebbian Learning），构建在线记忆、离线反思与价值对齐的闭环系统。

---

## 一、 前置条件与基础模型架构 (Prerequisites)

为了保证后续的知识蒸馏与路由映射，我们将基础架构进行以下约束：

1. **教师模型 (Teacher Model)**：
   * 选用 **Gemma MoE 架构**（例如 Gemma 4 MoE 等多专家变体）。
2. **骨干网络模型 (Backbone Model)**：
   * 参考 `reference/minimind` 文件夹下的 Minimind 65M 设计，构建一个名为 **Gemma 4 100M** 的小模型；第一版 backbone 保持 `d_model=768`，约 `103.5M` 参数。
   * **结构借鉴**：参考 Gemma 4 26B A4B 的 hybrid attention、RMSNorm、GELU-tanh、tied embedding 等结构风格，但不照搬其完整 MoE 拓扑。
   * **Backbone Expert 设定**：基础预训练阶段只保留 `1` 个普通 FFN expert，相当于 dense backbone。Gemma 4 的 `128` routed experts 不在 backbone 中复刻。
   * **Memory Expert 设定**：后续扩展出来的 experts 全部作为 memory experts，用于在线写入、检索和反思巩固；这些 experts 是本项目的记忆机制，不是 teacher MoE experts 的一比一拷贝。
3. **数据集 (Dataset)**：
   * 基础预训练采用 **SmolLM2-135M style 10B token mix**。
   * **Simple Wikipedia** 英文数据集作为在线体验的语料。
---

## 二、 训练与运行流程详解 (Training Process)

整个实验包含九个步骤，分为基础模型训练、MoE 专家扩展与 Hebbian 在线写入、以及基于教师标签的离线反思训练：

### 1. 基础模型预训练 (Step 1)
* 训练并收敛一个基础的 **Gemma 100M** 骨干模型。此时网络具备基本的语言建模与生成能力。

### 2. MoE 专家扩展 (Step 2)
* 为训练好的 Gemma 100M 骨干模型的 MoE 层扩充新的记忆专家参数（New Experts）。

### 3. 路由对齐与初始化 (Step 3)
* 路由（Router）的数量和初始化权重（Initiation Parameters）**完全抄自教师模型**（通过教师模型的路由层进行参数映射或提取）。

### 4. 记忆专家初始化与冻结设定 (Step 4)
* **新专家 (New Experts) 初始化**：全部参数初始化为 **0**（保证在未写入前无任何信号干扰）。
* **梯度冻结**：完全冻结 **Router** 和 **Backbone** 的所有梯度，此时无任何反向传播。

### 5. 在线 Hebbian 体验写入 (Step 5)
* 运行 Simple Wikipedia 进行自回归推理（Inference）。
* 在前向传播过程中，使用 **Hebbian Oja BCM (Bienenstock-Cooper-Munro)** 方法就地更新 New Expert 的权重参数。
* 这是一个**非梯度的、纯局部激活调制更新**。

### 6. 参数冻结切换 (Step 6)
* 冻结新专家（New Experts）的所有参数。
* **解冻骨干网络（Unfreeze Backbone）**。
* **暂时不解冻 Router**（保持 Router 的冻结状态）。

### 7. 教师标签五元组生成 (Step 7)
* 使用教师模型对 Simple Wikipedia 语料进行标注，产生以下五元组标签：
  $$\{ \text{Simple Wiki}, \text{Summary (摘要)}, \text{Association (联想词/链)}, \text{Interesting/Dumb (兴趣度分类)}, \text{Follow-up Question (追问)} \}$$

### 8. 离线反思与巩固训练 (Step 8)
* 利用步骤 7 生成的五元组数据，采用有监督微调（SFT）训练解冻的 Backbone 网络，使其学会以下五种核心能力：
  * **a) 从 Memory Expert 检索信息的能力 (Retrieval)**：学会读取并解码保存在可塑权重专家中的内容。
  * **b) 摘要能力 (Summary)**：学会对输入的 Wikipedia 语料进行高质提炼。
  * **c) 教师价值观对齐 (Value Alignment)**：学会像教师模型一样评判一条记忆是 `interesting` 还是 `dumb`。
  * **d) 关联联想能力 (Association)**：学习在不同概念间建立关联链。
  * **e) 追问主动探索能力 (Exploring by Questioning)**：学会在遇到感兴趣的内容时生成合理的追问。

### 9. 自动 Harness 调度闭环 (Step 9)
* 系统外层套接一个控制 Harness 软件。
* **触发机制**：当在线体验阶段（Step 5）处理完 $N$ 个 Token 之后，自动触发状态切换至反思巩固阶段（Step 6/8）。
