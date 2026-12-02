package com.agentx.ai.core.model;

import com.baomidou.mybatisplus.core.toolkit.IdWorker;

/**
 * 一次 Agent 调用的执行上下文。
 *
 * @param rootConversationId 业务会话 ID，跨整棵 Agent 树保持不变
 * @param storageSessionKey  当前 Agent 的会话存储键
 * @param executionId        当前节点本次执行 ID
 * @param parentExecutionId  父节点执行 ID，根节点为 null
 * @param agentPath          完整 Agent 路径，例如 master/rag_agent/document_agent
 * @param depth              嵌套深度，根节点为 0
 * @param maxDepth           当前执行树允许的最大深度
 */
public record AgentExecutionContext(
        String rootConversationId,
        String storageSessionKey,
        String executionId,
        String parentExecutionId,
        String agentPath,
        int depth,
        int maxDepth
) {

    public AgentExecutionContext {
        agentPath = agentPath == null || agentPath.isBlank() ? "root" : agentPath;
    }

    public static AgentExecutionContext root(String conversationId, String agentName) {
        return root(conversationId, conversationId, agentName);
    }

    public static AgentExecutionContext root(String rootConversationId, String storageSessionKey,
                                              String agentName) {
        String executionId = "run_" + IdWorker.getIdStr();
        String path = agentName == null || agentName.isBlank() ? "root" : agentName;
        return new AgentExecutionContext(
                rootConversationId,
                storageSessionKey,
                executionId,
                null,
                path,
                0,
                Integer.MAX_VALUE);
    }

    public boolean isRoot() {
        return depth == 0;
    }

    public boolean containsAgent(String agentName) {
        if (agentName == null || agentName.isBlank()) {
            return false;
        }
        for (String segment : agentPath.split("/")) {
            if (agentName.equals(segment)) {
                return true;
            }
        }
        return false;
    }
}
