# MoE Token 执行位置优化方案

## 1 方法

在 MoE 训练中，对每个 token，原始路由算法已经给出其 top-k experts。本文不改变该专家选择结果，而是研究：在给定 top-k experts 后，如何选择这些 experts 的执行 GPU，从而降低单步训练时间。

FINEMOE 按照最小化最大负载来建模；NETMOE（ICLR 2025）通过通信建模，让 intra-node 和 inter-node 通信最小。

本文方案建模计算和 dispatch 通信，通过优化 token 的执行位置来减少通信开销并控制计算负载。

## 1.1 优化目标

本文的最终目标是最小化单步训练时间。当前阶段采用如下近似：

$$
\min T_{step} = \min \max \{T_{comm}, T_{comp}\}
$$

其中：

$$
T_{comm} = T_{dispatch}
$$

$$
T_{comp} = c \cdot \max_{g \in G} L_g
$$

本文直接优化：

$$
\min_x \max \{T_{dispatch}(x), T_{comp}(x)\}
$$

其中，$x$ 是 token-expert 的执行位置。

### A. 定义变量

设当前层参与计算的 sample 集合为：

$$
S, \quad |S| = B
$$

其中，$B$ 可视为当前层的 batch size。

每个 sample $s \in S$ 由若干 token 组成，记为：

$$
T(s)
$$

全部 token 集合记为：

$$
T = \bigcup_{s \in S} T(s)
$$

每个 token $t$ 的 selected experts 集合记为：

$$
E(t)
$$

每个 expert $e$ 可执行的 GPU 副本集合记为：

$$
G(e) \subseteq G
$$

设 sample $s$ 的原始 owner GPU 为：

$$
src(s) \in G
$$

## 1.2 决策变量

本文保留 token-expert 的执行位置作为核心决策变量。

定义：

$$
x_{t,e,g} \in \{0,1\}
$$

表示 token $t$ 的 selected expert $e$ 是否在 GPU $g$ 上执行。

约束为：

$$
\sum_{g \in G(e)} x_{t,e,g} = 1, \quad \forall t,\ e \in E(t)
$$

也就是说，每个 token-expert work 必须被分配到一个合法 GPU 副本上执行。

## 1.3 计算时间建模

GPU 的计算负载按 token-expert work 计数，而不是按 token 数计数。

定义 GPU $g$ 的负载为：

$$
L_g = \sum_{t \in T} \sum_{e \in E(t)} x_{t,e,g}
$$

于是，计算时间定义为：

$$
T_{comp} = c \cdot \max_{g \in G} L_g
$$

其中，$c$ 表示单个 token-expert work 的平均计算代价。

## 1.4 Dispatch 通信时间建模

### A. GPU-level Dedup

由执行变量 $x_{t,e,g}$，定义 token 是否涉及 GPU $g$：

$$
p_{t,g} =
\mathbf{1}
\left[
\sum_{e \in E(t)} x_{t,e,g} \ge 1
\right]
$$

该定义包含 GPU-level dedup。其含义是：

- 若 token $t$ 的多个 selected experts 在同一 GPU 上执行，则 dispatch 时只需向该 GPU 发送一次；
- 通信代价按 token 涉及的不同 GPU 数计，而不是按 selected expert 数计。

### B. Communication Model

采用 $\alpha-\beta$ 模型进行通信时间建模：

$$
T = \alpha + \beta V
$$

dispatch 将 sample 中各 token 的输入表示，从原始 owner GPU 发往需要执行其 selected experts 的 GPU。

对 sample $s$ 和 GPU $g$，定义 dispatch 的字节量为：

$$
B^d_{s,g} =
\sum_{t \in T(s)} p_{t,g} \cdot b_{in}(t)
$$

其中，$b_{in}(t)$ 表示 token $t$ 输入表示的大小。

如果 $g = src(s)$，则这些 token 本来就在本地，不需要实际通信。

因此，总 dispatch 通信量定义为：

$$
V_{dispatch} =
\sum_{s \in S}
\sum_{g \in G}
\mathbf{1}[g \ne src(s)] B^d_{s,g}
$$

对应的 dispatch 通信时间定义为：

$$
T_{dispatch} = \alpha_{dispatch} + \beta_{dispatch} V_{dispatch}
$$

## 1.5 最终优化问题

GPU-level 的优化问题可以写为：

$$
\min_x \max \{T_{dispatch}(x), T_{comp}(x)\}
$$

subject to：

$$
\sum_{g \in G(e)} x_{t,e,g} = 1,
\quad \forall t,\ e \in E(t)
$$

$$
x_{t,e,g} \in \{0,1\},
\quad \forall t,\ e \in E(t),\ g \in G(e)
$$

求解上，有两个选择：精确解和启发式解。启发式解可能是局部最优。

个人偏向启发式解法，因为变量之间相互强耦合，且问题规模随 sample 数、token 数、expert 数和 GPU 数迅速增长。

## 1.6 启发式求解策略

本文采用 sample-aware greedy 构造 + 局部搜索修正的启发式方法。

### 1. Sample 级 Anchor GPU 选择

在构造初始执行位置之前，先为每个 sample 选一个主聚集 GPU（anchor GPU），作为 greedy 分配时的优先参考。

对 sample $s$ 的每个候选 GPU $g$，定义其支持度为：

$$
AnchorScore(s,g)
=
\#\{(t,e)\ |\ t \in T(s),\ e \in E(t),\ g \in G(e)\}
$$

即，GPU $g$ 能直接承载 sample $s$ 中多少个 token-expert 对。

然后优先选择支持度最高的 GPU 作为 sample 的 anchor。

若有并列，则优先选择当前更空闲、或更接近 sample 原始 owner 的 GPU。

### 2. Greedy 分配 Token-Expert 对

在 sample 的 anchor 确定后，再逐个为该 sample 的 token-expert 对选择执行 GPU。

对于某个待分配的 $(t,e)$，对每个候选 GPU $g \in G(e)$，尝试计算把它放到 $g$ 后的新目标值：

$$
Score(t,e,g)
=
\max
\{
T'_{dispatch}(g),
T'_{comp}(g)
\}
$$

这里：

- $T'_{dispatch}(g)$ 表示若把 $(t,e)$ 放到 GPU $g$ 后新的 dispatch 时间；
- $T'_{comp}(g)$ 表示新的最大 GPU 计算时间。

然后选择使 $Score(t,e,g)$ 最小的 GPU：

$$
g^\star
=
\arg \min_{g \in G(e)}
Score(t,e,g)
$$

为了提高可行性与效率，采用如下处理顺序：

- 先按 sample 处理；
- 每个 sample 内，优先处理“候选 GPU 数更少”的 token；
- 每个 token 内，再优先处理“候选 GPU 数更少”的 expert。

可选空间小的 token-expert 对更容易成为后续分配瓶颈，因此应优先放置。

### 3. 局部搜索修正

通过 greedy 得到一个初始执行位置之后，再用局部搜索进一步修正，包含以下三类局部操作：

- 单点重分配：将某个 token-expert 对 $(t,e)$ 从当前 GPU $g$ 迁移到另一个合法 GPU $g'$，若目标值下降则接受；
- 两点交换：交换两个 token-expert 对的执行 GPU，若目标值下降则接受；
- sample 级迁移：对某个 sample $s$，尝试将其中所有能落到某张 GPU 的 token-expert 对尽量迁移到同一 anchor GPU，若目标值下降则接受。

### 4. 停止条件

每轮局部搜索后重新计算：

$$
T_{step}
=
\max
\{
T_{dispatch}(x),
T_{comp}(x)
\}
$$

若满足以下任一条件，则停止：

1. 相比上一轮，$T_{step}$ 的下降小于预设阈值；
2. 达到最大迭代次数；
3. 执行位置 $x$ 不再发生变化。

## 1.7 CV 指标

$$
CV =
\frac{Standard\ Deviation}{Mean}
$$

其中：

$$
Standard\ Deviation
=
\sqrt{
\frac{
\sum (measured\ value\ of\ each\ expert - Mean)^2
}{
number\ of\ experts
}
}
$$

$$
Mean
=
\frac{
\sum measured\ value\ of\ each\ expert
}{
number\ of\ experts
}
$$
