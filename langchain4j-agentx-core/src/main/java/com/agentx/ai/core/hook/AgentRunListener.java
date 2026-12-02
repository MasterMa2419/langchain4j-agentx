package com.agentx.ai.core.hook;

import com.agentx.ai.core.model.AgentExecutionContext;

/**
 * Agent 运行监听器，用于观察根节点与 SubAgent 执行树。
 *
 * <p>监听器随 {@code RunnableParams} 在 Agent 树内传递，不会写入暂停状态等持久化数据。
 * 实现应保证线程安全，且不能抛出影响 Agent 执行的异常。
 */
public interface AgentRunListener {

    default void onAgentStarted(AgentExecutionContext context, String query) {
    }

    /**
     * @param status completed / paused / failed / interrupted / unknown
     */
    default void onAgentFinished(AgentExecutionContext context, String query,
                                 String status, String answer) {
    }
}
