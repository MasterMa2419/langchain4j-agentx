package com.agentx.ai.core.tools;

import com.agentx.ai.core.context.compress.catalog.CatalogEntry;
import com.agentx.ai.core.context.compress.catalog.CatalogStore;
import com.agentx.ai.core.sandbox.ToolCallContext;
import dev.langchain4j.agent.tool.P;
import dev.langchain4j.agent.tool.Tool;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;

/**
 * 历史目录查询工具（V1_0_M1）—— 配合目录式上下文压缩使用。
 *
 * <p>目录式压缩把历史原文完整存入 {@code agentx_context_catalog} 表，上下文中只保留
 * 「历史信息目录」。LLM 看到目录中的 detailId 或需要按主题找历史细节时，
 * 先用 {@code catalog_search} 检索条目，再用 {@code catalog_load} 取回原文，
 * 从而保证压缩后细节不丢失。
 *
 * <p>会话隔离：通过 {@link ToolCallContext} 获取当前执行的 conversationId，
 * 检索与取回都限定在当前会话内。
 *
 * @author bigchui
 */
public class CatalogQueryTool {

    private static final Logger log = LoggerFactory.getLogger(CatalogQueryTool.class);

    private static final int MAX_RETURN_CHARS = 32000;

    private final CatalogStore catalogStore;
    private final int maxSearchResults;

    public CatalogQueryTool(CatalogStore catalogStore, int maxSearchResults) {
        this.catalogStore = catalogStore;
        this.maxSearchResults = maxSearchResults > 0 ? maxSearchResults : 10;
    }

    public CatalogQueryTool(CatalogStore catalogStore) {
        this(catalogStore, 10);
    }

    @Tool(name = "catalog_search", value = """
            按关键词检索已被目录式压缩的历史条目。当你在上下文中看到 [历史信息目录] 时，
            目录只含标题与关键词，完整原文在数据库中；需要某段历史的细节时，
            先用本工具按主题/人名/路径/接口名等关键词检索条目，再用返回的 detailId
            调用 catalog_load 取回原文。无需历史细节时不要调用。
            """)
    public String catalogSearch(
            @P(value = "检索关键词（人名、地名、文件路径、接口名、主题词等）", required = true) String keyword) {
        if (catalogStore == null) {
            return "[error] catalog store unavailable";
        }
        String conversationId = ToolCallContext.current().conversationId();
        if (conversationId == null) {
            return "[error] 当前执行上下文缺少 conversationId，无法检索历史目录";
        }
        try {
            List<CatalogEntry> entries = catalogStore.searchEntries(
                    conversationId, keyword, maxSearchResults);
            if (entries.isEmpty()) {
                return "[not_found] 未找到与「" + keyword + "」匹配的历史目录条目，"
                        + "可换关键词重试，或确认该细节是否发生在压缩之前";
            }
            StringBuilder sb = new StringBuilder();
            sb.append("[目录检索结果] 关键词「").append(keyword).append("」命中 ")
              .append(entries.size()).append(" 条：\n");
            for (CatalogEntry e : entries) {
                sb.append('[').append(e.entryNo()).append("] detailId=")
                  .append(e.detailId()).append(" | 标题：").append(e.title());
                if (e.keywords() != null && !e.keywords().isBlank()) {
                    sb.append(" | 关键词：").append(e.keywords());
                }
                if (e.note() != null && !e.note().isBlank()) {
                    sb.append(" | 说明：").append(e.note());
                }
                sb.append('\n');
            }
            sb.append("需要某条的完整原文时，调用 catalog_load(detailId) 取回。");
            log.info("[CatalogQueryTool] search keyword={}, hits={}", keyword, entries.size());
            return sb.toString();
        } catch (Exception e) {
            log.warn("[CatalogQueryTool] catalog_search failed: {}", e.getMessage());
            return "[error] " + e.getMessage();
        }
    }

    @Tool(name = "catalog_load", value = """
            按 detailId 取回一段被目录式压缩的历史原文（完整内容，不丢失细节）。
            detailId 来自上下文中的 [历史信息目录] 或 catalog_search 的返回。
            只在确实需要该段细节时调用，无需细节时不要调用。
            """)
    public String catalogLoad(
            @P(value = "目录条目中的 detailId（UUID）", required = true) String detailId) {
        if (catalogStore == null) {
            return "[error] catalog store unavailable";
        }
        String conversationId = ToolCallContext.current().conversationId();
        if (conversationId == null) {
            return "[error] 当前执行上下文缺少 conversationId，无法取回历史原文";
        }
        try {
            String text = catalogStore.loadDetail(conversationId, detailId);
            if (text == null || text.isBlank()) {
                return "[not_found] detailId=" + detailId + " 不存在或不属于当前会话";
            }
            if (text.length() > MAX_RETURN_CHARS) {
                text = text.substring(0, MAX_RETURN_CHARS)
                        + "\n...[truncated, total " + text.length() + " chars]";
            }
            log.info("[CatalogQueryTool] loaded detailId={}, chars={}", detailId, text.length());
            return text;
        } catch (Exception e) {
            log.warn("[CatalogQueryTool] catalog_load failed: {}", e.getMessage());
            return "[error] " + e.getMessage();
        }
    }
}
