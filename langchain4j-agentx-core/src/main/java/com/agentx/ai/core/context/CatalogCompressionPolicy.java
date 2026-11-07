package com.agentx.ai.core.context;

/**
 * 目录式上下文压缩策略配置（V1_0_M1 新增）。
 *
 * <p>与 {@link ContextPolicy}（L1-L6 渐进式摘要/offload 链）互斥：配置本对象后，
 * ReactAgent 走目录式压缩——历史消息按轮次分段，<b>原文完整存入
 * {@code agentx_context_catalog} 表（细节不丢失）</b>，上下文中只保留一份
 * LLM 生成的语义目录；后续模型通过 {@code catalog_search} / {@code catalog_load}
 * 工具按目录检索并取回原文细节。
 *
 * <h3>单位约定</h3>
 * <ul>
 *   <li><b>token</b>：{@link #tokenThreshold}、{@link #minSegmentTokens}、
 *       {@link #minCompressionTokens}，用 {@link TokenEstimator} 估算</li>
 *   <li><b>字符数</b>：{@link #llmSegmentChars}（送给 LLM 生成目录的单段文本上限）</li>
 *   <li><b>消息条数</b>：{@link #lastKeep}、{@link #msgThreshold}</li>
 * </ul>
 *
 * <pre>{@code
 * CatalogCompressionPolicy.defaults()
 *
 * CatalogCompressionPolicy.builder()
 *     .lastKeep(80)
 *     .tokenThreshold(60000)
 *     .minSegmentTokens(1500)
 *     .build()
 * }</pre>
 *
 * @param lastKeep                   保护区大小。最近 N 条消息不参与目录压缩。默认 50
 * @param msgThreshold               外层门禁的消息数阈值，达到后才尝试压缩。默认 100
 * @param tokenThreshold             外层门禁的 token 阈值。默认 90000（≈ 128K × 0.7）
 * @param minSegmentTokens           分段闭合阈值：累积轮次达到该 token 数后切成一段。
 *                                   段越小、目录条目越细、检索越准。默认 2000
 * @param minCompressionTokens       单次压缩的最小总 token，低于该值不压缩（避免目录碎片化）。默认 5000
 * @param maxSegmentsPerCompression  单次压缩最多处理的段数（= 最多生成的目录条目数）。默认 8
 * @param llmSegmentChars            送给 LLM 生成目录条目的单段文本上限（字符）。
 *                                   仅影响目录质量，<b>不影响入库原文的完整性</b>。默认 6000
 * @param maxSearchResults           {@code catalog_search} 单次返回的条目上限。默认 10
 * @author bigchui
 */
public record CatalogCompressionPolicy(
        int lastKeep,
        int msgThreshold,
        int tokenThreshold,
        int minSegmentTokens,
        int minCompressionTokens,
        int maxSegmentsPerCompression,
        int llmSegmentChars,
        int maxSearchResults
) {

    public static final int DEFAULT_LAST_KEEP = 50;
    public static final int DEFAULT_MSG_THRESHOLD = 100;
    public static final int DEFAULT_TOKEN_THRESHOLD = 90000;
    public static final int DEFAULT_MIN_SEGMENT_TOKENS = 2000;
    public static final int DEFAULT_MIN_COMPRESSION_TOKENS = 5000;
    public static final int DEFAULT_MAX_SEGMENTS_PER_COMPRESSION = 8;
    public static final int DEFAULT_LLM_SEGMENT_CHARS = 6000;
    public static final int DEFAULT_MAX_SEARCH_RESULTS = 10;

    public static CatalogCompressionPolicy defaults() {
        return new CatalogCompressionPolicy(
                DEFAULT_LAST_KEEP,
                DEFAULT_MSG_THRESHOLD,
                DEFAULT_TOKEN_THRESHOLD,
                DEFAULT_MIN_SEGMENT_TOKENS,
                DEFAULT_MIN_COMPRESSION_TOKENS,
                DEFAULT_MAX_SEGMENTS_PER_COMPRESSION,
                DEFAULT_LLM_SEGMENT_CHARS,
                DEFAULT_MAX_SEARCH_RESULTS
        );
    }

    public static Builder builder() {
        return new Builder();
    }

    public static class Builder {
        private int lastKeep = DEFAULT_LAST_KEEP;
        private int msgThreshold = DEFAULT_MSG_THRESHOLD;
        private int tokenThreshold = DEFAULT_TOKEN_THRESHOLD;
        private int minSegmentTokens = DEFAULT_MIN_SEGMENT_TOKENS;
        private int minCompressionTokens = DEFAULT_MIN_COMPRESSION_TOKENS;
        private int maxSegmentsPerCompression = DEFAULT_MAX_SEGMENTS_PER_COMPRESSION;
        private int llmSegmentChars = DEFAULT_LLM_SEGMENT_CHARS;
        private int maxSearchResults = DEFAULT_MAX_SEARCH_RESULTS;

        public Builder lastKeep(int v) { this.lastKeep = v; return this; }
        public Builder msgThreshold(int v) { this.msgThreshold = v; return this; }
        public Builder tokenThreshold(int v) { this.tokenThreshold = v; return this; }
        public Builder minSegmentTokens(int v) { this.minSegmentTokens = v; return this; }
        public Builder minCompressionTokens(int v) { this.minCompressionTokens = v; return this; }
        public Builder maxSegmentsPerCompression(int v) { this.maxSegmentsPerCompression = v; return this; }
        public Builder llmSegmentChars(int v) { this.llmSegmentChars = v; return this; }
        public Builder maxSearchResults(int v) { this.maxSearchResults = v; return this; }

        public CatalogCompressionPolicy build() {
            return new CatalogCompressionPolicy(
                    lastKeep, msgThreshold, tokenThreshold,
                    minSegmentTokens, minCompressionTokens,
                    maxSegmentsPerCompression, llmSegmentChars,
                    maxSearchResults
            );
        }
    }
}
