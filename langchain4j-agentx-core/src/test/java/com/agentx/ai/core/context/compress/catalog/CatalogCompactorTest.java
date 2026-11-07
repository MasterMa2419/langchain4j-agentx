package com.agentx.ai.core.context.compress.catalog;

import com.agentx.ai.core.context.CatalogCompressionPolicy;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * 目录式上下文压缩测试（V1_0_M1）。
 * <p>
 * 使用内存假模型与内存 CatalogStore，无需真实 LLM API / 数据库。验证点：
 * <ul>
 *   <li>历史段被压成「历史信息目录」，原文完整入库、细节不丢失</li>
 *   <li>LLM 目录生成失败时回退规则条目，压缩不被 LLM 抖动阻塞</li>
 *   <li>无 conversationId 时不压缩（宁可不压，不丢细节）</li>
 *   <li>入库失败的段放弃压缩，消息保持原样</li>
 *   <li>已有目录消息不会被再次压缩</li>
 *   <li>未达外层门禁时不压缩</li>
 * </ul>
 */
class CatalogCompactorTest {

    private static final Pattern DETAIL_ID_PATTERN = Pattern.compile("detailId=([0-9a-fA-F-]{36})");

    // ==================== 测试替身 ====================

    /** 返回固定目录 JSON 的假模型；response 为 null 时模拟 LLM 调用失败。 */
    static final class FakeCatalogModel implements ChatModel {
        private final String response;

        FakeCatalogModel(String response) {
            this.response = response;
        }

        @Override
        public Set<dev.langchain4j.model.chat.Capability> supportedCapabilities() {
            return Set.of();
        }

        @Override
        public ChatResponse doChat(ChatRequest request) {
            if (response == null) {
                throw new IllegalStateException("llm unavailable");
            }
            return ChatResponse.builder().aiMessage(AiMessage.from(response)).build();
        }
    }

    /** 内存 CatalogStore：捕获 saveDetail 数据，支持模拟写失败。 */
    static final class InMemoryCatalogStore implements CatalogStore {

        record Row(String conversationId, long sessionId, CatalogEntry entry, String text) {
        }

        final Map<String, Row> rows = new LinkedHashMap<>();
        boolean failNextSave = false;

        @Override
        public boolean saveDetail(String conversationId, long sessionId, String detailId,
                                  int entryNo, String title, String keywords, String note,
                                  String detailText) {
            if (failNextSave) {
                failNextSave = false;
                return false;
            }
            rows.put(conversationId + "|" + detailId,
                    new Row(conversationId, sessionId,
                            new CatalogEntry(entryNo, detailId, title, keywords, note), detailText));
            return true;
        }

        @Override
        public List<CatalogEntry> searchEntries(String conversationId, String keyword, int limit) {
            String kw = keyword != null ? keyword.trim() : "";
            return rows.values().stream()
                    .filter(r -> r.conversationId().equals(conversationId))
                    .filter(r -> kw.isEmpty()
                            || contains(r.entry().title(), kw)
                            || contains(r.entry().keywords(), kw)
                            || contains(r.entry().note(), kw))
                    .map(Row::entry)
                    .sorted((a, b) -> Integer.compare(a.entryNo(), b.entryNo()))
                    .limit(limit)
                    .toList();
        }

        @Override
        public String loadDetail(String conversationId, String detailId) {
            Row row = rows.get(conversationId + "|" + detailId);
            return row != null && row.conversationId().equals(conversationId) ? row.text() : null;
        }

        private static boolean contains(String haystack, String needle) {
            return haystack != null && haystack.contains(needle);
        }
    }

    // ==================== 场景数据 ====================

    private static CatalogCompressionPolicy policy() {
        return CatalogCompressionPolicy.builder()
                .lastKeep(2)
                .msgThreshold(4)
                .tokenThreshold(999999)
                .minSegmentTokens(10)
                .minCompressionTokens(20)
                .maxSegmentsPerCompression(8)
                .llmSegmentChars(6000)
                .maxSearchResults(10)
                .build();
    }

    /** sys + 两轮历史（u1/a1、u2/a2）+ 当前轮 u3。 */
    private static List<ChatMessage> buildMessages() {
        List<ChatMessage> messages = new ArrayList<>();
        messages.add(SystemMessage.from("你是测试助手"));
        messages.add(UserMessage.from("请查询北京今天的天气，包括温度和湿度，"
                + "然后给出是否适合出门运动的结论，谢谢。"));
        messages.add(AiMessage.from("已查询：北京今天晴，温度 25 度，湿度 40%，适合出门运动。"));
        messages.add(UserMessage.from("那上海呢？顺便把昨天讨论的部署方案再确认一遍。"));
        messages.add(AiMessage.from("上海今天多云，温度 22 度。部署方案按上周五确认的灰度发布执行。"));
        messages.add(UserMessage.from("好的，先从灰度 10% 开始。"));
        return messages;
    }

    private static final String LLM_RESPONSE =
            "[{\"seg\":1,\"title\":\"北京天气查询\",\"keywords\":\"北京、天气、温度、湿度\","
                    + "\"note\":\"查询北京天气并给出适合运动的结论\"}]";

    private static String catalogTextOf(List<ChatMessage> messages) {
        return messages.stream()
                .filter(CatalogCompactor::isCatalogMessage)
                .map(m -> ((AiMessage) m).text())
                .findFirst()
                .orElse(null);
    }

    // ==================== 用例 ====================

    @Test
    void compressesHistoryIntoCatalogWithFullDetailStored() {
        InMemoryCatalogStore store = new InMemoryCatalogStore();
        CatalogCompactor compactor = new CatalogCompactor(
                policy(), new FakeCatalogModel(LLM_RESPONSE), store, null);
        List<ChatMessage> messages = buildMessages();

        compactor.compact(messages, "好的，先从灰度 10% 开始。", "conv-1", 100L);

        // 历史段 [u1, a1] 被删除，替换为一条目录消息
        assertThat(messages).hasSize(5);
        String catalogText = catalogTextOf(messages);
        assertThat(catalogText).isNotNull();
        assertThat(catalogText).startsWith(CatalogCompactor.CATALOG_MESSAGE_PREFIX);
        assertThat(catalogText).contains("北京天气查询");
        assertThat(catalogText).contains("北京、天气、温度、湿度");
        assertThat(catalogText).contains("catalog_search");
        assertThat(catalogText).contains("catalog_load");

        // detailId 与库中记录一致
        Matcher m = DETAIL_ID_PATTERN.matcher(catalogText);
        assertThat(m.find()).isTrue();
        String detailId = m.group(1);

        assertThat(store.rows).hasSize(1);
        InMemoryCatalogStore.Row row = store.rows.get("conv-1|" + detailId);
        assertThat(row).isNotNull();
        assertThat(row.entry().entryNo()).isEqualTo(1);
        assertThat(row.entry().title()).isEqualTo("北京天气查询");
        assertThat(row.sessionId()).isEqualTo(100L);
        // 原文完整入库（细节不丢失）
        assertThat(row.text()).contains("请查询北京今天的天气");
        assertThat(row.text()).contains("已查询：北京今天晴");

        // 未被压缩的当前轮消息保持原样
        ChatMessage last = messages.get(messages.size() - 1);
        assertThat(last).isInstanceOf(UserMessage.class);
        assertThat(((UserMessage) last).singleText()).isEqualTo("好的，先从灰度 10% 开始。");
    }

    @Test
    void fallsBackToRuleEntriesWhenLlmFails() {
        InMemoryCatalogStore store = new InMemoryCatalogStore();
        CatalogCompactor compactor = new CatalogCompactor(
                policy(), new FakeCatalogModel(null), store, null);
        List<ChatMessage> messages = buildMessages();

        compactor.compact(messages, null, "conv-2", 101L);

        // LLM 失败不阻塞压缩：仍产生目录，条目为规则生成
        String catalogText = catalogTextOf(messages);
        assertThat(catalogText).isNotNull();
        assertThat(catalogText).startsWith(CatalogCompactor.CATALOG_MESSAGE_PREFIX);
        assertThat(catalogText).contains("请查询北京今天的天气");  // 规则标题 = 首条 user 原话
        assertThat(catalogText).contains("规则生成");
        assertThat(store.rows).hasSize(1);
    }

    @Test
    void skipsCompressionWithoutConversationId() {
        InMemoryCatalogStore store = new InMemoryCatalogStore();
        CatalogCompactor compactor = new CatalogCompactor(
                policy(), new FakeCatalogModel(LLM_RESPONSE), store, null);
        List<ChatMessage> messages = buildMessages();
        int originalSize = messages.size();

        compactor.compact(messages, null, null, 0L);

        // 无 conversationId：不压缩（宁可不压，也不让细节丢失）
        assertThat(messages).hasSize(originalSize);
        assertThat(catalogTextOf(messages)).isNull();
        assertThat(store.rows).isEmpty();
    }

    @Test
    void keepsSegmentWhenDetailSaveFails() {
        InMemoryCatalogStore store = new InMemoryCatalogStore();
        store.failNextSave = true;
        CatalogCompactor compactor = new CatalogCompactor(
                policy(), new FakeCatalogModel(LLM_RESPONSE), store, null);
        List<ChatMessage> messages = buildMessages();
        int originalSize = messages.size();

        compactor.compact(messages, null, "conv-3", 102L);

        // 入库失败 → 该段放弃压缩，消息保持原样（细节不因压缩丢失）
        assertThat(messages).hasSize(originalSize);
        assertThat(catalogTextOf(messages)).isNull();
        assertThat(store.rows).isEmpty();
    }

    @Test
    void doesNotRecompressExistingCatalogMessage() {
        InMemoryCatalogStore store = new InMemoryCatalogStore();
        CatalogCompactor compactor = new CatalogCompactor(
                policy(), new FakeCatalogModel(LLM_RESPONSE), store, null);

        List<ChatMessage> messages = new ArrayList<>();
        messages.add(SystemMessage.from("你是测试助手"));
        messages.add(UserMessage.from("第一轮问题：请查询北京今天的天气，"
                + "包括温度和湿度，然后给出是否适合出门运动的结论。"));
        messages.add(AiMessage.from("已查询：北京今天晴，温度 25 度，湿度 40%。"));
        String oldCatalog = CatalogCompactor.CATALOG_MESSAGE_PREFIX
                + " 1 段历史原文已完整存入数据库（细节未丢失）。\n"
                + "[1] 标题：旧目录 | detailId=11111111-2222-3333-4444-555555555555";
        messages.add(AiMessage.from(oldCatalog));
        messages.add(UserMessage.from("第二轮问题：那上海呢？顺便确认部署方案。"));
        messages.add(AiMessage.from("上海多云 22 度，部署按灰度发布执行。"));
        messages.add(UserMessage.from("好的，先从灰度 10% 开始。"));

        compactor.compact(messages, null, "conv-4", 103L);

        // 旧目录原样保留，且未被卷入新压缩段
        List<String> catalogTexts = messages.stream()
                .filter(CatalogCompactor::isCatalogMessage)
                .map(m -> ((AiMessage) m).text())
                .toList();
        assertThat(catalogTexts).hasSize(2);
        assertThat(catalogTexts).anyMatch(t -> t.equals(oldCatalog));
        // 旧目录的 detailId 没有被重新入库（它不属于本次压缩）
        assertThat(store.rows.keySet()).noneMatch(k -> k.contains("11111111-2222-3333-4444-555555555555"));
    }

    @Test
    void doesNothingWhenGateNotPassed() {
        InMemoryCatalogStore store = new InMemoryCatalogStore();
        CatalogCompressionPolicy strictPolicy = CatalogCompressionPolicy.builder()
                .msgThreshold(100)
                .tokenThreshold(999999)
                .minSegmentTokens(10)
                .minCompressionTokens(20)
                .build();
        CatalogCompactor compactor = new CatalogCompactor(
                strictPolicy, new FakeCatalogModel(LLM_RESPONSE), store, null);
        List<ChatMessage> messages = buildMessages();
        int originalSize = messages.size();

        compactor.compact(messages, null, "conv-5", 104L);

        // 未达外层门禁：不进入压缩
        assertThat(messages).hasSize(originalSize);
        assertThat(catalogTextOf(messages)).isNull();
        assertThat(store.rows).isEmpty();
    }

    @Test
    void searchAndLoadRespectConversationScope() {
        InMemoryCatalogStore store = new InMemoryCatalogStore();
        store.saveDetail("conv-a", 1L, "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                1, "北京天气查询", "北京、天气", "查询天气", "北京原文");
        store.saveDetail("conv-b", 2L, "ffffffff-0000-1111-2222-333333333333",
                1, "上海天气查询", "上海、天气", "查询天气", "上海原文");

        // 关键词命中两个会话，但按 conversationId 隔离
        List<CatalogEntry> hitsA = store.searchEntries("conv-a", "天气", 10);
        assertThat(hitsA).hasSize(1);
        assertThat(hitsA.get(0).detailId()).isEqualTo("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee");

        assertThat(store.loadDetail("conv-a", "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"))
                .isEqualTo("北京原文");
        // 跨会话取回被拒绝
        assertThat(store.loadDetail("conv-a", "ffffffff-0000-1111-2222-333333333333"))
                .isNull();
    }
}
