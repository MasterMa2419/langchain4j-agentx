package com.agentx.ai.core.context;

import dev.langchain4j.data.message.ChatMessage;

import java.util.List;

/**
 * 上下文压缩执行器抽象 — 统一 {@link ContextCompactor}（L1-L6 策略链）
 * 与目录式压缩（V1_0_M1 {@code CatalogCompactor}）的接入契约。
 *
 * <p>{@code ContextCompactionHook} 依赖本接口而非具体实现，
 * 使 ReactAgent 可按配置在两套压缩逻辑之间切换。
 *
 * @author bigchui
 */
@FunctionalInterface
public interface CompactionExecutor {

    /**
     * 执行一次上下文压缩。实现应就地修改 {@code messages} 列表；
     * 未达到压缩条件时应直接返回、不修改列表。
     *
     * @param messages       当前工作消息列表（可变，就地压缩）
     * @param query          当前用户问题（可为 null）
     * @param conversationId 会话 ID（可为 null，为 null 时通常跳过压缩）
     * @param sessionId      会话实例 ID
     */
    void compact(List<ChatMessage> messages, String query, String conversationId, long sessionId);
}
