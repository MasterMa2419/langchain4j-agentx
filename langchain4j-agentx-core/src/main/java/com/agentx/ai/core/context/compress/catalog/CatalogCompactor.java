package com.agentx.ai.core.context.compress.catalog;

import com.alibaba.fastjson2.JSON;
import com.alibaba.fastjson2.JSONArray;
import com.alibaba.fastjson2.JSONObject;
import com.agentx.ai.core.context.CatalogCompressionPolicy;
import com.agentx.ai.core.context.CompactionExecutor;
import com.agentx.ai.core.context.TokenEstimator;
import com.agentx.ai.core.context.compress.LlmSummarizer;
import com.agentx.ai.core.memory.store.SessionMessageStore;
import com.agentx.ai.core.prompt.PromptConstants;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.ChatModel;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.UUID;

/**
 * 目录式上下文压缩器（V1_0_M1）。
 *
 * <p>与 {@link com.agentx.ai.core.context.ContextCompactor}（L1-L6 策略链）二选一：
 * ReactAgent 配置了 {@link CatalogCompressionPolicy} 时走本类，否则走原策略链。
 *
 * <h2>压缩流程（每轮 LLM 调用前）</h2>
 * <ol>
 *   <li>外层门禁：消息数或 token 达到阈值才进入</li>
 *   <li>扫描历史区（受 lastKeep 保护、不含当前轮），按 user→最终assistant 轮次配对，
 *       跳过已有的目录消息（不重复压缩），贪心合并为若干段</li>
 *   <li>一次 LLM 调用为所有段生成语义目录条目（title/keywords/note）；
 *       LLM 失败时回退为规则条目（首条 user 原话 + 段内工具名），压缩不被 LLM 抖动阻塞</li>
 *   <li>逐段把<b>完整原文</b>连同条目元数据存入 {@code agentx_context_catalog} 表；
 *       入库失败的段放弃压缩（宁可不压，不让细节丢失）</li>
 *   <li>删除已入库的段，在原位置插入一条「历史信息目录」消息，覆盖写 working_messages</li>
 * </ol>
 *
 * <p>后续模型看到目录后，可调用 {@code catalog_search(keyword)} 检索条目、
 * {@code catalog_load(detailId)} 取回原文细节——压缩后细节不丢失。
 *
 * @author bigchui
 */
public class CatalogCompactor implements CompactionExecutor {

    private static final Logger log = LoggerFactory.getLogger(CatalogCompactor.class);

    /** 目录消息前缀。用于识别已有目录消息，避免被再次压缩。 */
    public static final String CATALOG_MESSAGE_PREFIX = "[历史信息目录]";

    private static final int TITLE_MAX_CHARS = 100;
    private static final int KEYWORDS_MAX_CHARS = 300;
    private static final int NOTE_MAX_CHARS = 300;
    private static final int FALLBACK_TITLE_CHARS = 30;

    private final CatalogCompressionPolicy policy;
    private final ChatModel chatModel;
    private final CatalogStore catalogStore;
    private final SessionMessageStore sessionMessageStore;
    private final LlmSummarizer summarizer;

    public CatalogCompactor(CatalogCompressionPolicy policy, ChatModel chatModel,
                            CatalogStore catalogStore, SessionMessageStore sessionMessageStore) {
        this.policy = policy;
        this.chatModel = chatModel;
        this.catalogStore = catalogStore;
        this.sessionMessageStore = sessionMessageStore;
        this.summarizer = new LlmSummarizer(chatModel);
    }

    @Override
    public void compact(List<ChatMessage> messages, String query,
                        String conversationId, long sessionId) {
        if (messages == null || messages.size() <= 2) {
            return;
        }
        // 目录式压缩依赖数据库保存原文：无会话 ID 或无存储时直接跳过（不压缩 > 细节丢失）
        if (conversationId == null || catalogStore == null) {
            log.debug("[CatalogCompactor] skip: conversationId or catalogStore unavailable");
            return;
        }
        if (!outerGatePassed(messages)) {
            return;
        }

        int latestUser = latestUserMsgIndex(messages);
        if (latestUser < 0) {
            return;
        }
        int scanEnd = Math.min(latestUser, Math.max(0, messages.size() - policy.lastKeep()));
        if (scanEnd <= 0) {
            return;
        }

        List<int[]> pairs = findUserAssistantPairs(messages, scanEnd);
        if (pairs.isEmpty()) {
            return;
        }
        List<int[]> groups = groupPairs(messages, pairs);
        if (groups.isEmpty()) {
            return;
        }

        int totalTokens = 0;
        for (int[] g : groups) {
            totalTokens += TokenEstimator.estimateTokens(messages.subList(g[0], g[1]));
        }
        if (totalTokens < policy.minCompressionTokens()) {
            return;
        }

        // 1) 一次 LLM 调用生成全部段的目录条目（失败回退规则条目）
        List<CatalogDraft> drafts = generateDrafts(messages, groups, query);

        // 2) 逐段入库：入库失败的段放弃压缩，保证上下文里的细节不会因压缩而丢失
        List<int[]> savedGroups = new ArrayList<>();
        List<String> savedDetailIds = new ArrayList<>();
        List<CatalogEntry> savedEntries = new ArrayList<>();
        int entryNo = 0;
        for (int i = 0; i < groups.size(); i++) {
            int[] g = groups.get(i);
            CatalogDraft draft = drafts.get(i);
            String detailId = UUID.randomUUID().toString();
            String detailText = LlmSummarizer.buildConversationText(messages.subList(g[0], g[1]));
            entryNo++;
            boolean ok = catalogStore.saveDetail(conversationId, sessionId, detailId, entryNo,
                    draft.title(), draft.keywords(), draft.note(), detailText);
            if (!ok) {
                entryNo--;
                log.warn("[CatalogCompactor] saveDetail failed, segment kept as-is: [{}, {})",
                        g[0], g[1]);
                continue;
            }
            savedGroups.add(g);
            savedDetailIds.add(detailId);
            savedEntries.add(new CatalogEntry(entryNo, detailId,
                    draft.title(), draft.keywords(), draft.note()));
        }
        if (savedGroups.isEmpty()) {
            return;
        }

        // 3) 删除已入库的段（倒序，避免下标漂移），在首段原位置插入目录消息
        String catalogText = buildCatalogMessage(savedEntries);
        int insertAt = savedGroups.get(0)[0];
        for (int i = savedGroups.size() - 1; i >= 0; i--) {
            int[] g = savedGroups.get(i);
            for (int j = g[1] - 1; j >= g[0]; j--) {
                messages.remove(j);
            }
        }
        messages.add(insertAt, AiMessage.from(catalogText));

        persistWorkingMessages(conversationId, sessionId, messages);
        log.info("[CatalogCompactor] compressed {} segments into catalog: entries={}, "
                        + "totalTokens={}, messages={}",
                savedGroups.size(), savedEntries.size(), totalTokens, messages.size());
    }

    // ==================== 门禁与分段 ====================

    /** 外层门禁：消息数或 token 超限才进入压缩。对齐 ContextCompactor。 */
    private boolean outerGatePassed(List<ChatMessage> messages) {
        if (messages.size() >= policy.msgThreshold()) {
            return true;
        }
        return TokenEstimator.estimateTokens(messages) >= policy.tokenThreshold();
    }

    /** 最近一条 UserMessage 的索引（历史区/当前轮分界）。 */
    private int latestUserMsgIndex(List<ChatMessage> messages) {
        for (int i = messages.size() - 1; i >= 0; i--) {
            if (messages.get(i) instanceof UserMessage) {
                return i;
            }
        }
        return -1;
    }

    /**
     * 扫描历史区，按 user→最终assistant（无 toolExecutionRequests）配对轮次。
     * 目录消息本身不作为配对终点（避免旧目录被当作 assistant 卷入压缩）。
     */
    private List<int[]> findUserAssistantPairs(List<ChatMessage> messages, int upperBound) {
        List<int[]> pairs = new ArrayList<>();
        int currentUserIndex = -1;
        for (int i = 0; i < upperBound; i++) {
            ChatMessage msg = messages.get(i);
            if (msg instanceof SystemMessage) {
                continue;
            }
            if (msg instanceof UserMessage) {
                currentUserIndex = i;
                continue;
            }
            if (isCatalogMessage(msg)) {
                // 目录消息是压缩产物：不作为轮次终点，且其后的配对从下一条 user 重新开始
                currentUserIndex = -1;
                continue;
            }
            if (isFinalAssistantResponse(msg) && currentUserIndex >= 0 && i > currentUserIndex) {
                pairs.add(new int[]{currentUserIndex, i});
                currentUserIndex = -1;
            }
        }
        return pairs;
    }

    private boolean isFinalAssistantResponse(ChatMessage msg) {
        if (!(msg instanceof AiMessage am)) {
            return false;
        }
        return am.toolExecutionRequests() == null || am.toolExecutionRequests().isEmpty();
    }

    /** 判断是否为已生成的目录消息（识别前缀，防止重复压缩）。 */
    public static boolean isCatalogMessage(ChatMessage msg) {
        if (!(msg instanceof AiMessage am) || am.text() == null) {
            return false;
        }
        return am.text().startsWith(CATALOG_MESSAGE_PREFIX);
    }

    /**
     * 把配对轮次贪心合并为压缩段：累积轮次直到 token ≥ minSegmentTokens 闭合一段。
     * 遇到已有目录消息则断开（目录消息永不进入段内），末尾不足阈值的残段留给下次压缩。
     */
    private List<int[]> groupPairs(List<ChatMessage> messages, List<int[]> pairs) {
        List<int[]> groups = new ArrayList<>();
        int[] current = null;
        for (int[] pair : pairs) {
            int start = pair[0];
            int endExclusive = pair[1] + 1;
            // 段内或段间存在目录消息 → 断开，已有目录保持原位
            if (containsCatalogMessage(messages, current != null ? current[0] : start, endExclusive)) {
                if (current != null) {
                    if (TokenEstimator.estimateTokens(
                            messages.subList(current[0], current[1])) >= policy.minSegmentTokens()) {
                        groups.add(current);
                    }
                    current = null;
                }
                if (containsCatalogMessage(messages, start, endExclusive)) {
                    continue;
                }
            }
            if (current == null) {
                current = new int[]{start, endExclusive};
            } else {
                current[1] = endExclusive;
            }
            if (TokenEstimator.estimateTokens(
                    messages.subList(current[0], current[1])) >= policy.minSegmentTokens()) {
                groups.add(current);
                current = null;
                if (groups.size() >= policy.maxSegmentsPerCompression()) {
                    break;
                }
            }
        }
        // 末尾残段不足阈值：不压缩，留给下一轮
        return groups;
    }

    private boolean containsCatalogMessage(List<ChatMessage> messages, int from, int to) {
        for (int i = from; i < to && i < messages.size(); i++) {
            if (isCatalogMessage(messages.get(i))) {
                return true;
            }
        }
        return false;
    }

    // ==================== 目录条目生成 ====================

    /** 单段目录条目草稿（title/keywords/note）。 */
    private record CatalogDraft(String title, String keywords, String note) {
    }

    /**
     * 一次 LLM 调用为全部段生成目录条目；LLM 失败或解析不出时逐段回退规则条目。
     * 返回列表与 groups 一一对齐。
     */
    private List<CatalogDraft> generateDrafts(List<ChatMessage> messages,
                                              List<int[]> groups, String query) {
        List<String> segmentTexts = new ArrayList<>();
        for (int[] g : groups) {
            String text = LlmSummarizer.buildConversationText(messages.subList(g[0], g[1]));
            int maxChars = policy.llmSegmentChars();
            if (text.length() > maxChars) {
                // 仅截断「送给 LLM 生成条目」的视图；入库原文仍是完整消息
                text = text.substring(0, maxChars) + "\n...[该段后续内容已截断，完整原文已入库]";
            }
            segmentTexts.add(text);
        }

        CatalogDraft[] drafts = new CatalogDraft[groups.size()];
        try {
            String raw = summarizer.summarize(PromptConstants.CONTEXT_CATALOG_SYSTEM_PROMPT,
                    PromptConstants.buildCatalogUserPrompt(segmentTexts, query));
            parseDrafts(raw, drafts);
        } catch (Exception e) {
            log.warn("[CatalogCompactor] catalog generation failed: {}", e.getMessage());
        }

        for (int i = 0; i < drafts.length; i++) {
            if (drafts[i] == null) {
                drafts[i] = fallbackDraft(messages, groups.get(i));
            }
        }
        return List.of(drafts);
    }

    /** 解析 LLM 返回的 JSON 数组，按 seg 编号回填 drafts。 */
    private void parseDrafts(String raw, CatalogDraft[] drafts) {
        if (raw == null || raw.isBlank()) {
            return;
        }
        String json = raw.trim();
        int fenceStart = json.indexOf("```");
        if (fenceStart >= 0) {
            int jsonStart = json.indexOf('[', fenceStart);
            int jsonEnd = json.lastIndexOf(']');
            if (jsonStart >= 0 && jsonEnd > jsonStart) {
                json = json.substring(jsonStart, jsonEnd + 1);
            }
        }
        int arrStart = json.indexOf('[');
        int arrEnd = json.lastIndexOf(']');
        if (arrStart < 0 || arrEnd <= arrStart) {
            return;
        }
        JSONArray array = JSON.parseArray(json.substring(arrStart, arrEnd + 1));
        for (int i = 0; i < array.size(); i++) {
            JSONObject obj = array.getJSONObject(i);
            if (obj == null) {
                continue;
            }
            Integer segValue = obj.getInteger("seg");
            if (segValue == null) {
                continue;
            }
            int seg = segValue;
            if (seg < 1 || seg > drafts.length || drafts[seg - 1] != null) {
                continue;
            }
            String title = obj.getString("title");
            if (title == null || title.isBlank()) {
                continue;
            }
            drafts[seg - 1] = new CatalogDraft(
                    truncate(title, TITLE_MAX_CHARS),
                    truncate(obj.getString("keywords"), KEYWORDS_MAX_CHARS),
                    truncate(obj.getString("note"), NOTE_MAX_CHARS));
        }
    }

    /** LLM 不可用时的规则条目：首条 user 原话做标题、段内工具名做关键词。 */
    private CatalogDraft fallbackDraft(List<ChatMessage> messages, int[] group) {
        String title = null;
        Set<String> toolNames = new LinkedHashSet<>();
        for (int i = group[0]; i < group[1]; i++) {
            ChatMessage msg = messages.get(i);
            if (msg instanceof UserMessage um && title == null) {
                String text = um.singleText();
                if (text != null && !text.isBlank()) {
                    title = text.strip().replaceAll("\\s+", " ");
                }
            }
            if (msg instanceof AiMessage am && am.toolExecutionRequests() != null) {
                am.toolExecutionRequests().forEach(tc -> toolNames.add(tc.name()));
            }
        }
        if (title == null) {
            title = "历史片段（第 " + (group[0] + 1) + "~" + group[1] + " 条消息）";
        }
        String keywords = toolNames.isEmpty() ? "历史对话"
                : String.join("、", toolNames);
        return new CatalogDraft(truncate(title, FALLBACK_TITLE_CHARS),
                truncate(keywords, KEYWORDS_MAX_CHARS),
                "规则生成（LLM 目录生成不可用，原文已入库）");
    }

    // ==================== 目录消息与持久化 ====================

    /** 组装「历史信息目录」消息：条目 + 检索工具指引。 */
    private String buildCatalogMessage(List<CatalogEntry> entries) {
        StringBuilder sb = new StringBuilder();
        sb.append(CATALOG_MESSAGE_PREFIX)
          .append(' ').append(entries.size())
          .append(" 段历史原文已完整存入数据库（细节未丢失）。")
          .append("需要细节时：先调用 catalog_search(keyword) 按关键词检索条目，")
          .append("再调用 catalog_load(detailId) 取回原文。\n");
        for (CatalogEntry e : entries) {
            sb.append('[').append(e.entryNo()).append("] 标题：").append(e.title());
            if (e.keywords() != null && !e.keywords().isBlank()) {
                sb.append(" | 关键词：").append(e.keywords());
            }
            if (e.note() != null && !e.note().isBlank()) {
                sb.append(" | 说明：").append(e.note());
            }
            sb.append(" | detailId=").append(e.detailId()).append('\n');
        }
        return sb.toString().stripTrailing();
    }

    /** 压缩发生时把当前 messages 视图覆盖写到 working_messages（对齐 ContextCompactor）。 */
    private void persistWorkingMessages(String conversationId, long sessionId,
                                        List<ChatMessage> messages) {
        if (conversationId == null || sessionMessageStore == null) {
            return;
        }
        try {
            sessionMessageStore.replaceMessages(
                    conversationId, sessionId, "working_messages", messages);
        } catch (Exception e) {
            log.warn("[CatalogCompactor] Failed to persist working_messages: {}", e.getMessage());
        }
    }

    private static String truncate(String s, int maxChars) {
        if (s == null) {
            return null;
        }
        String stripped = s.strip();
        if (stripped.length() <= maxChars) {
            return stripped;
        }
        return stripped.substring(0, maxChars);
    }
}
