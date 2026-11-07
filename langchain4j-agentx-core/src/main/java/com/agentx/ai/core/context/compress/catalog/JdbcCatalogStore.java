package com.agentx.ai.core.context.compress.catalog;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.jdbc.core.JdbcTemplate;

import javax.sql.DataSource;
import java.util.List;

/**
 * 基于 JDBC 的 {@link CatalogStore} 实现（V1_0_M1），
 * 将目录条目与压缩段原文持久化到 {@code agentx_context_catalog} 表。
 *
 * <p>与框架其他 DataSource 驱动组件（{@code TraceStore}、{@code SessionMessageStore}、
 * {@code JdbcPauseStateStore}）共享同一数据源，表由 {@link #initialize()} 幂等自动创建。
 *
 * <h2>表结构</h2>
 * <pre>
 * CREATE TABLE IF NOT EXISTS agentx_context_catalog (
 *     id              BIGINT       NOT NULL AUTO_INCREMENT  COMMENT '主键',
 *     conversation_id VARCHAR(100) NOT NULL                 COMMENT '会话ID',
 *     session_id      BIGINT       NOT NULL DEFAULT 0       COMMENT '会话实例ID',
 *     detail_id       VARCHAR(36)  NOT NULL                 COMMENT '详情UUID（目录条目引用键）',
 *     entry_no        INT          NOT NULL                 COMMENT '目录条目序号',
 *     title           VARCHAR(200) NOT NULL                 COMMENT '条目标题',
 *     keywords        VARCHAR(500) DEFAULT NULL             COMMENT '检索关键词（顿号分隔）',
 *     note            VARCHAR(500) DEFAULT NULL             COMMENT '一句话说明',
 *     detail_text     LONGTEXT     NOT NULL                 COMMENT '压缩段完整原文（不丢失）',
 *     created_at      TIMESTAMP    DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
 *     PRIMARY KEY (id),
 *     UNIQUE KEY uk_catalog_detail (conversation_id, detail_id),
 *     INDEX idx_catalog_conv_entry (conversation_id, entry_no)
 * ) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='AgentX 目录式上下文压缩详情表'
 * </pre>
 *
 * @author bigchui
 */
public class JdbcCatalogStore implements CatalogStore {

    private static final Logger log = LoggerFactory.getLogger(JdbcCatalogStore.class);

    static final String CREATE_TABLE_SQL = """
            CREATE TABLE IF NOT EXISTS agentx_context_catalog (
                id              BIGINT       NOT NULL AUTO_INCREMENT  COMMENT '主键',
                conversation_id VARCHAR(100) NOT NULL                 COMMENT '会话ID',
                session_id      BIGINT       NOT NULL DEFAULT 0       COMMENT '会话实例ID',
                detail_id       VARCHAR(36)  NOT NULL                 COMMENT '详情UUID（目录条目引用键）',
                entry_no        INT          NOT NULL                 COMMENT '目录条目序号',
                title           VARCHAR(200) NOT NULL                 COMMENT '条目标题',
                keywords        VARCHAR(500) DEFAULT NULL             COMMENT '检索关键词（顿号分隔）',
                note            VARCHAR(500) DEFAULT NULL             COMMENT '一句话说明',
                detail_text     LONGTEXT     NOT NULL                 COMMENT '压缩段完整原文（不丢失）',
                created_at      TIMESTAMP    DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
                PRIMARY KEY (id),
                UNIQUE KEY uk_catalog_detail (conversation_id, detail_id),
                INDEX idx_catalog_conv_entry (conversation_id, entry_no)
            ) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='AgentX 目录式上下文压缩详情表'
            """;

    private static final String INSERT_SQL = """
            INSERT INTO agentx_context_catalog
                (conversation_id, session_id, detail_id, entry_no, title, keywords, note, detail_text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """;

    private static final String SEARCH_SQL = """
            SELECT detail_id, entry_no, title, keywords, note
            FROM agentx_context_catalog
            WHERE conversation_id = ?
              AND (? IS NULL OR ? = ''
                  OR title LIKE CONCAT('%', ?, '%')
                  OR keywords LIKE CONCAT('%', ?, '%')
                  OR note LIKE CONCAT('%', ?, '%'))
            ORDER BY entry_no
            LIMIT ?
            """;

    private static final String LOAD_SQL = """
            SELECT detail_text FROM agentx_context_catalog
            WHERE conversation_id = ? AND detail_id = ?
            LIMIT 1
            """;

    private final JdbcTemplate jdbcTemplate;
    private volatile boolean initialized;

    public JdbcCatalogStore(DataSource dataSource) {
        this.jdbcTemplate = new JdbcTemplate(dataSource);
    }

    /** 自动建表（幂等），工厂方法在构造后调用。 */
    public void initialize() {
        if (initialized) return;
        synchronized (this) {
            if (initialized) return;
            jdbcTemplate.execute(CREATE_TABLE_SQL);
            initialized = true;
            log.info("[JdbcCatalogStore] table agentx_context_catalog ready");
        }
    }

    // ==================== CatalogStore 实现 ====================

    @Override
    public boolean saveDetail(String conversationId, long sessionId, String detailId,
                              int entryNo, String title, String keywords, String note,
                              String detailText) {
        ensureInitialized();
        if (conversationId == null || detailId == null || detailText == null) {
            return false;
        }
        try {
            jdbcTemplate.update(INSERT_SQL,
                    conversationId, sessionId, detailId, entryNo,
                    truncate(title, 200), truncate(keywords, 500),
                    truncate(note, 500), detailText);
            log.debug("[JdbcCatalogStore] saved convId={} detailId={} entryNo={} chars={}",
                    conversationId, detailId, entryNo, detailText.length());
            return true;
        } catch (Exception e) {
            // 写失败返回 false，调用方放弃压缩该段——宁可不压缩，也不让细节丢失
            log.warn("[JdbcCatalogStore] saveDetail failed: convId={} detailId={}: {}",
                    conversationId, detailId, e.getMessage());
            return false;
        }
    }

    @Override
    public List<CatalogEntry> searchEntries(String conversationId, String keyword, int limit) {
        ensureInitialized();
        if (conversationId == null) {
            return List.of();
        }
        String kw = keyword != null ? keyword.trim() : "";
        int max = limit > 0 ? limit : 10;
        try {
            return jdbcTemplate.query(SEARCH_SQL, (rs, rn) -> new CatalogEntry(
                            rs.getInt("entry_no"),
                            rs.getString("detail_id"),
                            rs.getString("title"),
                            rs.getString("keywords"),
                            rs.getString("note")),
                    conversationId, kw, kw, kw, kw, kw, max);
        } catch (Exception e) {
            log.warn("[JdbcCatalogStore] searchEntries failed: convId={}: {}",
                    conversationId, e.getMessage());
            return List.of();
        }
    }

    @Override
    public String loadDetail(String conversationId, String detailId) {
        ensureInitialized();
        if (conversationId == null || detailId == null || !isStandardUuid(detailId)) {
            return null;
        }
        try {
            List<String> rows = jdbcTemplate.query(LOAD_SQL,
                    (rs, rn) -> rs.getString("detail_text"), conversationId, detailId);
            return rows.isEmpty() ? null : rows.get(0);
        } catch (Exception e) {
            log.warn("[JdbcCatalogStore] loadDetail failed: convId={} detailId={}: {}",
                    conversationId, detailId, e.getMessage());
            return null;
        }
    }

    // ==================== helpers ====================

    private void ensureInitialized() {
        if (!initialized) initialize();
    }

    /** UUID 白名单校验，防 SQL 注入（与 SessionMessageStore.isStandardUuid 同思路）。 */
    private static boolean isStandardUuid(String s) {
        return s.length() == 36
                && s.chars().allMatch(c ->
                (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')
                        || (c >= 'A' && c <= 'F') || c == '-');
    }

    private static String truncate(String s, int maxChars) {
        if (s == null) {
            return null;
        }
        return s.length() <= maxChars ? s : s.substring(0, maxChars);
    }
}
