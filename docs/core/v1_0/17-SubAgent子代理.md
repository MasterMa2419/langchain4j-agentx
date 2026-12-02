# SubAgent 子代理与嵌套执行树

SubAgent 仍然不是一种独立运行模式，而是被包装成 `call_{name}` 工具注册给父 Agent。父 Agent 的 LLM 根据描述决定是否委派，子 Agent 完成执行后，把结果作为工具响应返回父 Agent。

本版在保持 1.0.1 默认行为不变的前提下，新增一套可选的嵌套执行能力：

- 子 Agent 可以继续挂载孙 Agent；
- 每次委派可以使用独立存储会话键；
- 整棵 Agent 树共享同一个业务 `conversationId`；
- 可以获取完整执行路径、父节点、深度和运行 ID；
- 可以通过运行监听器收集执行树，供应用层实现共享记忆。

框架只负责执行语义，不内置特定应用的共享记忆表。MySQL、Redis、记忆合并策略仍由应用层决定。

原生 `call_{name}` 工具提供一个必填参数 `message`，内容是完整自包含的任务描述。父 Agent 应把上下文、用户原话和约束条件写入该参数，而不是依赖子 Agent 读取父会话。

---

## 1. 两种策略：兼容模式与隔离模式

### 1.1 默认兼容模式

不传策略时，等价于 `SubAgentPolicy.LEGACY`：

```java
ReactAgent parent = ReactAgent.builder()
        .models(models)
        .subAgent(() -> ChatAgent.builder()
                .name("translator")
                .description("中英互译助手")
                .models(childModels)
                .build())
        .build();
```

行为与 1.0.1 一致：

| 项目 | 行为 |
|------|------|
| 子 Agent 存储键 | 复用父 Agent 的 `conversationId` |
| 子 Agent 会话持久化 | 关闭 |
| 多层嵌套 | 禁止 |
| 子 Agent `ask_user` | 禁止 |
| TraceStore | 复用父 Agent |

适合只把 SubAgent 当作“父 Agent 工具内部的一次隔离执行”的场景。

### 1.2 隔离子会话与多层嵌套

```java
ReactAgent documentAgent = ReactAgent.builder()
        .name("document_agent")
        .description("检索并解读文档")
        .models(documentModels)
        .dataSource(dataSource)
        .build();

ReactAgent ragAgent = ReactAgent.builder()
        .name("rag_agent")
        .description("知识库检索与问答")
        .models(ragModels)
        .dataSource(dataSource)
        .subAgent(() -> documentAgent, SubAgentPolicy.isolatedNested())
        .build();

ReactAgent master = ReactAgent.builder()
        .name("we-companion")
        .description("总编排：拆解任务并分派给子智能体")
        .models(masterModels)
        .dataSource(dataSource)
        .subAgent(() -> ragAgent, SubAgentPolicy.isolatedNested())
        .build();
```

上述结构形成的执行树为：

```text
we-companion                 depth=0
└── rag_agent                depth=1
    └── document_agent       depth=2
```

`SubAgentPolicy.isolatedNested()` 默认最大深度为 3，也可以指定：

```java
.subAgent(() -> ragAgent, SubAgentPolicy.isolatedNested(2))
```

深度限制是整棵树的累计限制。根节点 depth=0，根策略设置为 2 时，最多还能创建 depth=1 和 depth=2 的节点；孙节点即使配置了更大的 `maxDepth`，也不能突破祖先已经收紧的限制。

### 1.3 策略字段

| 字段 | 说明 |
|------|------|
| `sessionMode` | `LEGACY` 复用父存储键；`ISOLATED` 每次委派生成独立存储键 |
| `allowNested` | 当前子 Agent 是否允许持有 SubAgent 工具 |
| `maxDepth` | 当前节点及其后代允许的最大深度 |
| `allowAskUser` | 当前子 Agent 是否允许直接发起 HITL 提问 |

常用工厂方法：

```java
SubAgentPolicy.LEGACY                 // 兼容 1.0.1
SubAgentPolicy.isolated()             // 隔离子会话，但禁止当前子 Agent 再嵌套
SubAgentPolicy.isolatedNested()       // 隔离子会话 + 多层嵌套，默认最大深度 3
SubAgentPolicy.isolatedNested(5)      // 指定最大深度
```

> 当前 `allowAskUser` 默认关闭。第一阶段不支持子 Agent 的暂停状态自动上浮，推荐由根 Agent 统一向用户提问，子 Agent 缺信息时直接返回说明。

---

## 2. 执行上下文

每次根调用会创建 `AgentExecutionContext`，随后在 Agent 树内派生。

| 字段 | 含义 |
|------|------|
| `rootConversationId` | 业务会话 ID，整棵树保持不变 |
| `storageSessionKey` | 当前 Agent 实际使用的会话存储键 |
| `executionId` | 当前节点本次执行 ID |
| `parentExecutionId` | 父节点执行 ID，根节点为 `null` |
| `agentPath` | 完整路径，例如 `we-companion/rag_agent/document_agent` |
| `depth` | 当前深度，根节点为 0 |
| `maxDepth` | 当前执行树允许的最大深度 |

示例：

```text
rootConversationId = conv_123
storageSessionKey  = conv_123
executionId        = run_1001
parentExecutionId  = null
agentPath          = we-companion
depth              = 0

rootConversationId = conv_123
storageSessionKey  = conv_123:sub:sa_1002
executionId        = sa_1002
parentExecutionId  = run_1001
agentPath          = we-companion/rag_agent
depth              = 1
```

### 2.1 为什么需要两个会话 ID

`storageSessionKey` 解决的是 Agentx 会话存储隔离，`rootConversationId` 解决的是业务语义共享。

如果所有 Agent 共用一个存储键，会出现：

- `working_messages` 相互覆盖；
- 消息顺序错乱；
- 暂停状态互相干扰；
- 并发调用时串味。

如果只给子 Agent 独立键、不保留根业务 ID，又会导致工具参数、共享记忆和业务数据访问失去统一会话标识。

因此两者必须分开。

### 2.2 工具参数口径

隔离子会话模式下：

```text
RunnableParams.conversationId   = 当前节点的 storageSessionKey
toolParams.conversationId      = rootConversationId
```

Agentx 存储使用前者，业务工具通过后者继续拿到真实会话 ID。根调用创建执行上下文时，如果 `toolParams.conversationId` 存在，框架会把它作为 `rootConversationId`，同时保留 `RunnableParams.conversationId` 作为根 `storageSessionKey`，从而兼容“存储键与业务会话 ID 分离”的应用。

---

## 3. 会话存储边界

### 3.1 不修改数据库结构

本实现不新增 `storage_session_key` 字段。现有 `agentx_session` 已经按：

```text
conversation_id + state_key
```

区分消息视图。隔离子会话直接使用独立的 `conversation_id`：

```text
conv_123
conv_123:sub:sa_1002
conv_123:sub:sa_1003
```

因此无需数据库迁移。

### 3.2 子 Agent 需要配置自己的存储

`ISOLATED` 只改变会话键和持久化开关，不会自动复制父 Agent 的存储实例。需要持久化子 Agent 轨迹时，应为子 Agent 配置：

- `dataSource(dataSource)`；或
- `sessionMessageStore(...)`。

未配置存储时，子 Agent 仍可执行，但不会写入 `agentx_session`。

### 3.3 临时子会话的生命周期

框架不会自动删除子会话。应用层可以在共享记忆合并成功后清理：

```java
sharedMemoryService.cleanupSubSession(context.storageSessionKey());
```

建议清理顺序：

1. 根 Agent 执行结束；
2. 收集本轮所有节点的新增消息；
3. 写入共享记忆；
4. 确认写入成功；
5. 删除临时子会话；
6. 清理运行监听器中的临时状态。

写入失败时不要清理子会话，便于重试或排查。

---

## 4. 嵌套调用链

以 `we-companion → rag_agent → document_agent` 为例：

```text
we-companion 模型调用 call_rag_agent
  ↓
SubAgentTool 创建 rag_agent 执行上下文
  ↓
rag_agent 使用独立 storageSessionKey 执行
  ↓
rag_agent 模型调用 call_document_agent
  ↓
SubAgentTool 创建 document_agent 执行上下文
  ↓
document_agent 返回结果
  ↓
rag_agent 把结果当作工具响应继续推理
  ↓
rag_agent 返回最终结果
  ↓
we-companion 把结果当作工具响应继续推理
  ↓
we-companion 输出最终回答
```

孙 Agent 的事件会经过多层转发，但来源路径不会被覆盖。

---

## 5. 流式事件来源

`SubAgentSource` 新增 `path` 字段：

```java
public record SubAgentSource(
        String agentName,
        String subAgentId,
        String path
) {}
```

示例：

```text
agentName  = document_agent
subAgentId = sa_1003
path       = we-companion/rag_agent/document_agent
```

转发规则：

- 直接子 Agent 事件：使用当前子 Agent 的完整路径；
- 孙 Agent 事件：保留内层已经生成的完整路径；
- 根 Agent 事件：`source=null`。

前端可以按 `source.path` 展示完整归属，也可以按 `source.agentName` 展示当前节点名称。

---

## 6. 运行监听器

框架提供 `AgentRunListener`，用于观察根节点和 SubAgent 执行树。

```java
public interface AgentRunListener {
    default void onAgentStarted(
            AgentExecutionContext context,
            String query) {
    }

    default void onAgentFinished(
            AgentExecutionContext context,
            String query,
            String status,
            String answer) {
    }
}
```

注册：

```java
RecordingRunListener listener = new RecordingRunListener();

ReactAgent master = ReactAgent.builder()
        .name("we-companion")
        .models(models)
        .dataSource(dataSource)
        .subAgent(() -> ragAgent, SubAgentPolicy.isolatedNested())
        .runListener(listener)
        .build();
```

### 6.1 回调顺序

正常完成时：

```text
onAgentStarted(root)
onAgentStarted(root/rag_agent)
onAgentStarted(root/rag_agent/document_agent)
onAgentFinished(root/rag_agent/document_agent)
onAgentFinished(root/rag_agent)
onAgentFinished(root)
```

### 6.2 状态值

`onAgentFinished` 的 `status` 可能为：

| 状态 | 含义 |
|------|------|
| `completed` | 正常完成 |
| `paused` | 子 Agent 暂停 |
| `failed` | 执行失败 |
| `interrupted` | 用户中断 |
| `unknown` | 未显式标记终态，例如异常取消 |

### 6.3 线程安全要求

工具执行可能发生在 Reactor 的 `boundedElastic` 线程，因此监听器实现必须线程安全。推荐使用：

- `ConcurrentHashMap`；
- `CopyOnWriteArrayList`；
- 并发队列；
- 线程安全的执行树节点。

监听器异常会被框架捕获并记录，不会反向中断 Agent 执行。

### 6.4 监听器不会持久化

`AgentRunListener` 是运行时对象，不会写入 `PauseState` 或其他 JSON 数据。暂停恢复后如果需要监听器，应通过 Agent Builder 重新注入。

---

## 7. 如何接入跨 Agent 共享记忆

框架不规定共享记忆的存储介质。应用层可以按以下方式接入。

### 7.1 轮首读取

根 Agent 开始前，根据 `rootConversationId` 读取共享记忆快照，并注入根 Agent 输入：

```java
String memoryBlock = sharedMemoryService.buildBlock(
        conversationId,
        "master");

String query = sharedMemoryService.injectSharedMemory(
        conversationId,
        "master",
        userQuery);
```

需要避免把注入块再次写入共享记忆，否则会出现记忆套娃。

### 7.2 轮末收集执行树

监听器负责维护本次根运行的所有节点：

```java
final class SharedMemoryRunListener implements AgentRunListener {

    private final Map<String, AgentExecutionContext> running =
            new ConcurrentHashMap<>();

    @Override
    public void onAgentStarted(AgentExecutionContext context, String query) {
        running.put(context.executionId(), context);
    }

    @Override
    public void onAgentFinished(AgentExecutionContext context,
                                String query,
                                String status,
                                String answer) {
        running.remove(context.executionId());

        if (context.isRoot()) {
            commitRootTurn(context);
        }
    }

    private void commitRootTurn(AgentExecutionContext root) {
        // 1. 根据 root.rootConversationId 收集本轮所有节点
        // 2. 按 agentPath / parentExecutionId 重建执行树
        // 3. 从各节点 storageSessionKey 读取新增消息
        // 4. 写入应用层共享记忆
        // 5. 成功后清理临时子会话
    }
}
```

实际项目中，应在根运行开始时建立本轮节点集合，而不是只依赖 `running`，因为子节点完成回调会先于根节点发生。

### 7.3 推荐的共享记忆模型

```text
逻辑记忆：rootConversationId 维度，一份
    ↓
物理执行：每个 Agent 一个 storageSessionKey
    ↓
轮末合并：按执行树收集增量消息
    ↓
统一提交：MySQL / Redis / Vector DB 由应用层决定
```

这样可以同时获得：

- 跨 Agent 的业务上下文一致性；
- Agent 之间的存储隔离；
- 主智能体对共享记忆写入时机的控制；
- 子 Agent 完整轨迹可追溯。

### 7.4 同一轮内的可见性

默认情况下，子 Agent 通过父 Agent 传入的任务描述获得上下文，不会自动读取其他兄弟 Agent 的实时输出。

如果业务需要同一轮内共享中间结果，应显式提供：

- 父 Agent 下发的完整任务描述；
- 应用层共享黑板；
- 版本化记忆快照；
- 子 Agent 结果回流后的二次委派。

不要让多个 Agent 同时写同一个 `working_messages`。

---

## 8. 环检测与深度限制

### 8.1 环检测

框架根据 `agentPath` 的祖先段检测循环委派。

例如当前路径为：

```text
root/rag_agent
```

`rag_agent` 再次调用名为 `rag_agent` 的子 Agent 时，会被拒绝。

不同分支顺序调用同名 Agent 不会被误判，因为检测范围仅是当前祖先链。

### 8.2 深度限制

每层委派都会计算：

```java
maxDepth = min(父节点.maxDepth, 当前策略.maxDepth)
```

因此子策略不能放宽祖先已经设置的限制。

### 8.3 错误传播

校验失败会作为工具错误结果返回父 Agent，父 Agent 可以据此调整策略或结束任务，不会直接导致整个根运行崩溃。

---

## 9. AskUser 与暂停恢复

当前阶段的推荐模型是：

```text
用户 ↔ 根 Agent
         ↓ 任务描述
       子 Agent
         ↓ 缺少信息时返回
        根 Agent 统一 ask_user
```

不支持：

- 子 Agent 自动把 `ask_user` 暂停上浮给根 Agent；
- 多层暂停状态自动合并；
- 孙 Agent 独立恢复后自动回填整棵树。

`SubAgentPolicy` 保留了 `allowAskUser` 字段，但默认关闭。启用前需要同时设计暂停树和恢复路由。

---

## 10. 取消与预算

当前版本已具备：

- 单 Agent 最大轮数；
- 单 Agent LLM 重试次数；
- SubAgent 最大深度；
- 循环委派检测。

当前版本尚未具备：

- 根取消自动传播到整棵 Agent 树；
- 整棵树统一 token 预算；
- 整棵树统一 LLM 轮数预算；
- 整棵树统一耗时预算。

如果子 Agent 会执行写操作，应用层应额外传递取消标识，并在工具边界检查。

---

## 11. 从自定义 SubAgentToolset 迁移

如果应用层已经实现了类似 `AgentxSubAgentToolset` 的组件，可以按以下步骤迁移。

### 11.1 原来

```java
ReactAgent master = ReactAgent.builder()
        .tools(AgentTool.fromAnnotated(subAgentToolset))
        .build();
```

自定义 Toolset 内部负责：

- 创建子会话键；
- 复制 `RunnableParams`；
- 注册子运行；
- 转发流式事件；
- 轮末收集子会话。

### 11.2 迁移后

```java
ReactAgent master = ReactAgent.builder()
        .subAgent(() -> chatAgent, SubAgentPolicy.isolatedNested())
        .subAgent(() -> ragAgent, SubAgentPolicy.isolatedNested())
        .subAgent(() -> dataAgent, SubAgentPolicy.isolatedNested())
        .subAgent(() -> writeAgent, SubAgentPolicy.isolatedNested())
        .runListener(sharedMemoryRunListener)
        .build();
```

框架接管：

- 子会话键生成；
- 执行上下文派生；
- 嵌套校验；
- 流式来源路径；
- 子 Agent 生命周期回调。

应用层保留：

- 共享记忆表；
- 共享记忆注入；
- 轮末合并；
- Redis 缓存；
- 临时子会话清理。

### 11.3 迁移注意点

1. 子 Agent 需要配置自己的存储。
2. 业务工具继续从 `toolParams.conversationId` 读取真实会话 ID。
3. 不要再基于工具名前缀 `call_` 判断嵌套，应使用 `AgentTool.isSubAgent()`。
4. 监听器需要自行维护本轮完整节点集合。
5. 共享记忆提交成功后再清理子会话。

---

## 12. 测试覆盖

`SubAgentDelegationTest` 当前覆盖：

- ReactAgent 委派 ChatAgent；
- 默认策略关闭子 Agent 持久化；
- 流式事件来源转发；
- ReactAgent 子 Agent 委派；
- 默认策略拒绝真实嵌套 SubAgent；
- 多层嵌套隔离子会话；
- 完整事件路径保留；
- 根运行与子 Agent 生命周期回调；
- 根深度限制向下继承；
- SubAgent 必须设置 name。

运行：

```bash
mvn -pl langchain4j-agentx-core -am test
```

只运行 SubAgent 测试：

```bash
mvn -pl langchain4j-agentx-core -am test \
  -Dtest=SubAgentDelegationTest \
  -Dsurefire.failIfNoSpecifiedTests=false
```

---

## 13. 常见问题

### 13.1 为什么不直接让所有 Agent 共用一个 conversationId

因为 Agentx 的 `working_messages` 是整份替换写入。多个 Agent 共用存储键时，后写者会覆盖前写者，造成上下文丢失和顺序错乱。

### 13.2 为什么共享记忆不放在框架里

共享记忆涉及具体业务表、缓存、保留时长、压缩策略和权限控制。框架只提供执行上下文与生命周期监听，应用层决定记忆介质和合并规则。

### 13.3 子 Agent 会写父会话吗

`LEGACY` 模式不写子会话；`ISOLATED` 模式写独立子会话。两种模式下，子 Agent 的最终结果都会作为工具响应回到父 Agent 消息链。

### 13.4 是否必须使用 ReactAgent 作为父 Agent

是。当前只有 ReactAgent 支持 `.subAgent()`。ChatAgent 可以作为叶子 SubAgent，但不能作为父 Agent 继续挂载 SubAgent。

### 13.5 是否必须使用流式模型

嵌套本身不要求流式模型，但流式事件路径和 token 级转发依赖流式执行。只注入同步模型时会走框架现有的伪流式兼容路径。

---

## 14. 小结

本版 SubAgent 的核心模型是：

```text
工具形式委派
+ 显式执行上下文
+ 可配置隔离子会话
+ 多层嵌套与环检测
+ 完整事件来源路径
+ 根运行生命周期监听
```

框架负责“如何执行和追踪一棵 Agent 树”，应用层负责“这棵树产生什么记忆、如何保存、何时合并”。
