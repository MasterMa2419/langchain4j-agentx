package com.agentx.ai.samples.v1_0_M1;

import com.agentx.ai.core.agent.ReactAgent;
import com.agentx.ai.core.context.CatalogCompressionPolicy;
import com.agentx.ai.core.model.AgentTool;
import com.agentx.ai.core.model.RunnableParams;
import com.agentx.ai.core.model.ThinkingMode;
import com.agentx.ai.samples.TestConfig;
import com.agentx.ai.samples.v1_1.CompressionTestTools;
import dev.langchain4j.model.chat.ChatModel;
import org.springframework.jdbc.core.JdbcTemplate;

import javax.sql.DataSource;
import java.util.List;
import java.util.Map;

/**
 * V1_0_M1 目录式上下文压缩测试（流式）。
 * <p>
 * 与 {@code v1_1.CompressionLayerTest}（L1-L6 策略链）的区别：
 * 历史消息被压缩成一条「历史信息目录」，<b>原文完整存入 agentx_context_catalog 表（细节不丢失）</b>，
 * LLM 通过自动注入的 catalog_search / catalog_load 工具按目录检索并取回原文。
 * <p>
 * 修改 testNumber 切换测试场景，直接运行 main 方法即可：
 * <pre>
 * 1: 基础目录压缩 — 多轮对话触发压缩，验证 working_messages 出现 [历史信息目录]、
 *    agentx_context_catalog 表有完整原文
 * 2: 按需取回细节 — 压缩后追问依赖早期细节的问题，观察 LLM 调用
 *    catalog_search / catalog_load 取回原文作答
 * </pre>
 * <p>
 * 每个场景运行后查 agentx_session（working_messages）与 agentx_context_catalog 表验证。
 * 需要 MySQL 与真实 LLM API（见 secrets.properties）。
 *
 * @author bigchui
 */
public class CatalogCompressionTest {

    static int testNumber = 1;

    public static void main(String[] args) {
        TestConfig.printTestHeader("Catalog Compression Test (V1_0_M1) #" + testNumber);
        ChatModel chatModel = TestConfig.createDeepSeekV4ChatModel();
        DataSource dataSource = TestConfig.createMySqlDataSource();

        switch (testNumber) {
            case 1 -> testBasicCatalogCompression(chatModel, dataSource);
            case 2 -> testDetailReloadAfterCompression(chatModel, dataSource);
            default -> System.out.println("Unknown test number: " + testNumber);
        }
    }

    // ==================== 1: 基础目录压缩 ====================

    /**
     * 连续多轮（含工具调用）把历史推过门禁阈值，触发目录式压缩。
     * 验证点：上下文里出现 [历史信息目录]，原文完整落到 agentx_context_catalog。
     */
    static void testBasicCatalogCompression(ChatModel chatModel, DataSource dataSource) {
        ReactAgent agent = buildAgent(chatModel, dataSource, defaultPolicy());
        RunnableParams params = newParams();

        streamOnce(agent, "查一下北京天气", params);
        streamOnce(agent, "查一下上海天气", params);
        streamOnce(agent, "读取文档 project_plan", params);
        streamOnce(agent, "查一下广州天气", params);
        streamOnce(agent, "查一下深圳天气", params);
        streamOnce(agent, "总结一下之前所有的内容", params);

        verifyState(dataSource, params.getConversationId(), "BASIC");
    }

    // ==================== 2: 按需取回细节 ====================

    /**
     * 先制造若干带精确信息的历史（工具参数、文档内容），压缩后追问只有
     * 查看原文才能答对的细节，观察 LLM 是否走 catalog_search → catalog_load。
     */
    static void testDetailReloadAfterCompression(ChatModel chatModel, DataSource dataSource) {
        ReactAgent agent = buildAgent(chatModel, dataSource, defaultPolicy());
        RunnableParams params = newParams();

        streamOnce(agent, "读取文档 project_plan，把里面的负责人和截止日期告诉我，"
                + "然后查一下北京天气。", params);
        streamOnce(agent, "查一下上海天气，顺便读取文档 risk_list。", params);
        streamOnce(agent, "查一下成都天气。", params);
        streamOnce(agent, "查一下杭州天气。", params);
        // 关键追问：答案只存在于已被压缩的早期原文里
        streamOnce(agent, "之前读取的 project_plan 文档里，负责人是谁？截止日期是哪天？"
                + "如果细节已被压缩，请从历史目录中检索并取回原文回答。", params);

        verifyState(dataSource, params.getConversationId(), "RELOAD");
    }

    // ==================== 公共方法 ====================

    private static CatalogCompressionPolicy defaultPolicy() {
        return CatalogCompressionPolicy.builder()
                .lastKeep(6)
                .msgThreshold(12)
                .tokenThreshold(99999)
                .minSegmentTokens(300)
                .minCompressionTokens(500)
                .maxSegmentsPerCompression(8)
                .build();
    }

    private static ReactAgent buildAgent(ChatModel chatModel, DataSource dataSource,
                                         CatalogCompressionPolicy policy) {
        List<AgentTool> tools = AgentTool.fromAnnotated(new CompressionTestTools());
        return ReactAgent.builder()
                .chatModel(chatModel)
                .dataSource(dataSource)
                .thinkingMode(ThinkingMode.REASONING_CONTENT)
                .tools(tools)
                // 目录式压缩（V1_0_M1）：配置即走新逻辑，未配置走原 L1-L6 策略链
                .catalogCompression(policy)
                .maxRounds(15)
                .build();
    }

    private static RunnableParams newParams() {
        return TestConfig.buildParams(TestConfig.randomConvId(), TestConfig.randomUserId("user_catalog"));
    }

    private static void streamOnce(ReactAgent agent, String query, RunnableParams params) {
        System.out.println("\n>>> Q: " + query);
        agent.streamForResult(query, params)
                .doOnNext(TestConfig::printEvent)
                .doOnError(err -> System.err.println("Stream Error: " + err.getMessage()))
                .blockLast();
    }

    /**
     * 验证目录压缩落库：agentx_session 的 working_messages 应含 [历史信息目录]，
     * agentx_context_catalog 应有完整原文。
     */
    private static void verifyState(DataSource dataSource, String convId, String label) {
        JdbcTemplate jdbc = new JdbcTemplate(dataSource);
        System.out.println("\n--- [" + label + "] 落库验证 convId=" + convId + " ---");

        List<Map<String, Object>> catalogRows = jdbc.queryForList(
                "SELECT entry_no, detail_id, title, keywords, LENGTH(detail_text) AS detail_bytes "
                        + "FROM agentx_context_catalog WHERE conversation_id = ? ORDER BY entry_no",
                convId);
        if (catalogRows.isEmpty()) {
            System.out.println("[agentx_context_catalog] 无（未达压缩门禁，可调低 msgThreshold/tokenThreshold）");
        } else {
            System.out.println("[agentx_context_catalog] 共 " + catalogRows.size() + " 条详情：");
            catalogRows.forEach(row -> System.out.println("  [" + row.get("entry_no") + "] "
                    + "detailId=" + row.get("detail_id")
                    + " | 标题=" + row.get("title")
                    + " | 关键词=" + row.get("keywords")
                    + " | 原文=" + row.get("detail_bytes") + " bytes"));
        }

        List<Map<String, Object>> working = jdbc.queryForList(
                "SELECT state_data FROM agentx_session "
                        + "WHERE conversation_id = ? AND state_key = 'working_messages' "
                        + "ORDER BY item_index DESC LIMIT 1",
                convId);
        if (working.isEmpty()) {
            System.out.println("[working_messages] 无");
        } else {
            String data = String.valueOf(working.get(0).get("state_data"));
            int idx = data.indexOf("[历史信息目录]");
            System.out.println("[working_messages] 含目录消息: " + (idx >= 0));
            if (idx >= 0) {
                int end = Math.min(data.length(), idx + 500);
                System.out.println("  目录预览: " + data.substring(idx, end).replace("\\n", " "));
            }
        }
    }
}
