package com.agentx.ai.core.context.compress.catalog;

import java.util.List;

/**
 * 历史目录详情存储（V1_0_M1）。
 *
 * <p>目录式压缩的持久化侧：压缩段<b>原文完整入库</b>（不摘要、不截断），
 * 同时保存 LLM 生成的目录条目元数据；上下文中只保留目录，
 * 模型按需通过 {@link #searchEntries} 检索条目、{@link #loadDetail} 取回原文。
 *
 * <p>实现：{@link JdbcCatalogStore}（{@code agentx_context_catalog} 表）。
 * 所有方法均以 {@code conversationId} 隔离，避免跨会话泄漏。
 *
 * @author bigchui
 */
public interface CatalogStore {

    /**
     * 保存一个压缩段的目录条目 + 完整原文。
     *
     * @param conversationId 会话 ID
     * @param sessionId      会话实例 ID
     * @param detailId       详情 UUID（调用方生成，目录消息中引用）
     * @param entryNo        目录条目序号（从 1 开始）
     * @param title          条目标题
     * @param keywords       检索关键词（顿号分隔，可为 null）
     * @param note           一句话说明（可为 null）
     * @param detailText     该段完整原文
     * @return true 保存成功；false 保存失败（调用方应放弃压缩该段，保证细节不丢失）
     */
    boolean saveDetail(String conversationId, long sessionId, String detailId,
                       int entryNo, String title, String keywords, String note,
                       String detailText);

    /**
     * 按关键词检索目录条目（匹配标题/关键词/说明）。
     * 关键词为空时返回该会话全部条目。
     *
     * @param conversationId 会话 ID
     * @param keyword        检索关键词（可为 null/空白）
     * @param limit          最大返回条数
     * @return 条目列表（按 entryNo 升序，不含原文）
     */
    List<CatalogEntry> searchEntries(String conversationId, String keyword, int limit);

    /**
     * 按 detailId 取回压缩段完整原文。
     *
     * @param conversationId 会话 ID
     * @param detailId       详情 UUID
     * @return 原文文本；不存在或不属于该会话时返回 null
     */
    String loadDetail(String conversationId, String detailId);
}
