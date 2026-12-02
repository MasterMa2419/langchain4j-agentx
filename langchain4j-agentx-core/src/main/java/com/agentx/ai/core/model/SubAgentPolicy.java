package com.agentx.ai.core.model;

/**
 * SubAgent 委派策略。
 *
 * @param sessionMode    子 Agent 会话存储模式
 * @param allowNested    当前子 Agent 是否允许继续注册 SubAgent
 * @param maxDepth       允许的最大子 Agent 深度，根节点为 0
 * @param allowAskUser   当前子 Agent 是否允许直接发起 HITL 提问
 */
public record SubAgentPolicy(
        SessionMode sessionMode,
        boolean allowNested,
        int maxDepth,
        boolean allowAskUser
) {

    public enum SessionMode {
        /** 复用父 Agent 的存储会话键，保持 1.0.1 的兼容行为。 */
        LEGACY,
        /** 每次委派使用独立存储会话键，业务会话 ID 通过执行上下文保留。 */
        ISOLATED
    }

    public static final SubAgentPolicy LEGACY =
            new SubAgentPolicy(SessionMode.LEGACY, false, 1, false);

    public SubAgentPolicy {
        if (sessionMode == null) {
            throw new IllegalArgumentException("sessionMode 不能为空");
        }
        if (maxDepth < 1) {
            throw new IllegalArgumentException("maxDepth 必须大于等于 1");
        }
    }

    /** 多层嵌套 + 隔离子会话，默认最大深度为 3。 */
    public static SubAgentPolicy isolatedNested() {
        return isolatedNested(3);
    }

    public static SubAgentPolicy isolatedNested(int maxDepth) {
        return new SubAgentPolicy(SessionMode.ISOLATED, true, maxDepth, false);
    }

    /** 隔离子会话，但当前子 Agent 不能再挂载 SubAgent。 */
    public static SubAgentPolicy isolated() {
        return new SubAgentPolicy(SessionMode.ISOLATED, false, 1, false);
    }

    public boolean isIsolatedSession() {
        return sessionMode == SessionMode.ISOLATED;
    }
}
