package com.agentx.ai.core.context.compress.catalog;

/**
 * 目录条目（V1_0_M1）—— 上下文中「历史信息目录」的一行，
 * 指向数据库中该段历史的完整原文（detailId）。
 *
 * <p>1 个条目对应 1 个压缩段：条目负责语义检索（title/keywords/note），
 * detailId 负责取回原文，两者结合保证压缩后细节不丢失。
 *
 * @param entryNo   目录内条目序号（从 1 开始）
 * @param detailId  详情 UUID，{@code catalog_load(detailId)} 取回原文的键
 * @param title     条目标题（该段主题，LLM 生成）
 * @param keywords  检索关键词（顿号分隔，含人名/路径/接口名等精确词）
 * @param note      一句话说明（该段发生了什么、结论是什么）
 * @author bigchui
 */
public record CatalogEntry(
        int entryNo,
        String detailId,
        String title,
        String keywords,
        String note
) {
}
