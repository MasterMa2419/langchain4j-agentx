package com.agentx.ai.core.tools;

import com.agentx.ai.core.agent.Agent;
import com.agentx.ai.core.hook.AgentRunListener;
import com.agentx.ai.core.model.AgentResult;
import com.agentx.ai.core.model.AgentStreamEvent;
import com.agentx.ai.core.model.AgentTool;
import com.agentx.ai.core.model.AgentExecutionContext;
import com.agentx.ai.core.model.RunnableParams;
import com.agentx.ai.core.model.SubAgentPolicy;
import com.agentx.ai.core.model.SubAgentSource;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.model.chat.request.json.JsonObjectSchema;
import dev.langchain4j.service.tool.ToolExecutor;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import reactor.core.publisher.Sinks;

import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Supplier;

/**
 * SubAgent 工具：将任意 Agent 包装为父 Agent 的委派工具。
 *
 * <p>默认保持 1.0.1 行为；通过 {@link SubAgentPolicy} 可开启隔离子会话和多层嵌套。
 */
public class SubAgentTool {

    private static final Logger log = LoggerFactory.getLogger(SubAgentTool.class);
    private static final ObjectMapper objectMapper = new ObjectMapper();

    public static AgentTool create(String agentName, String description,
                                   Supplier<? extends Agent> agentProvider) {
        return create(agentName, description, agentProvider, SubAgentPolicy.LEGACY);
    }

    public static AgentTool create(String agentName, String description,
                                   Supplier<? extends Agent> agentProvider,
                                   SubAgentPolicy policy) {
        String toolName = "call_" + agentName;
        String toolDescription = description + "。将任务委派给此子Agent处理，它将返回处理结果。";

        ToolSpecification spec = ToolSpecification.builder()
                .name(toolName)
                .description(toolDescription)
                .parameters(JsonObjectSchema.builder()
                        .addStringProperty("message",
                                "完整自包含的任务描述，包含上下文、用户原话和约束条件")
                        .required("message")
                        .build())
                .build();
        ToolExecutor executor = (request, memoryId) ->
                execute(agentName, agentProvider, extractMessage(request), policy);
        return new AgentTool(spec, executor, true);
    }

    private static String extractMessage(ToolExecutionRequest request) {
        String args = request.arguments();
        if (args == null || args.isBlank()) {
            return "";
        }
        try {
            JsonNode node = objectMapper.readTree(args);
            if (node.has("message")) {
                return node.get("message").asText("");
            }
            return args;
        } catch (Exception e) {
            return args;
        }
    }

    private static String execute(String agentName, Supplier<? extends Agent> agentProvider,
                                   String message, SubAgentPolicy policy) {
        RunnableParams parentParams = ContextHolder.getParams();
        if (parentParams == null) {
            parentParams = RunnableParams.empty();
        }
        AgentExecutionContext parentContext = parentParams.getExecutionContext();
        if (parentContext == null) {
            parentContext = AgentExecutionContext.root(parentParams.getConversationId(), "root");
        }

        Agent subAgent = agentProvider.get();
        assertAllowed(subAgent, agentName, policy, parentContext);

        String executionId = "sa_" + IdWorker.getIdStr();
        AgentExecutionContext childContext = childContext(
                parentContext, agentName, executionId, policy);
        RunnableParams childParams = parentParams.toBuilder()
                .conversationId(childContext.storageSessionKey())
                .executionContext(childContext)
                .build();
        if (policy.isIsolatedSession() && childContext.rootConversationId() != null) {
            childParams = childParams.toBuilder()
                    .addToolParam("conversationId", childContext.rootConversationId())
                    .build();
        }

        Sinks.Many<AgentStreamEvent> parentSink = ContextHolder.getSink();
        AgentRunListener listener = parentParams.getRunListener();
        notify(listener, () -> listener.onAgentStarted(childContext, message));

        String status = "unknown";
        String answer = null;
        try {
            if (parentSink != null) {
                StreamingOutcome outcome = executeStreaming(childContext, subAgent, message, childParams, parentSink);
                answer = outcome.answer();
                status = outcome.status();
            } else {
                BlockingOutcome outcome = executeBlocking(childContext, subAgent, message, childParams);
                answer = outcome.answer();
                status = outcome.status();
            }
            return answer;
        } catch (RuntimeException e) {
            status = "failed";
            throw e;
        } finally {
            String finalStatus = status;
            String finalAnswer = answer;
            notify(listener, () -> listener.onAgentFinished(
                    childContext, message, finalStatus, finalAnswer));
        }
    }

    private static AgentExecutionContext childContext(AgentExecutionContext parent,
                                                       String agentName,
                                                       String executionId,
                                                       SubAgentPolicy policy) {
        String rootConversationId = parent.rootConversationId();
        String storageSessionKey = parent.storageSessionKey();
        if (policy.isIsolatedSession()) {
            String base = rootConversationId == null ? "sub" : rootConversationId;
            if (base.length() > 70) {
                base = base.substring(0, 70);
            }
            storageSessionKey = base + ":sub:" + executionId;
        }
        return new AgentExecutionContext(
                rootConversationId,
                storageSessionKey,
                executionId,
                parent.executionId(),
                parent.agentPath() + "/" + agentName,
                parent.depth() + 1,
                Math.min(parent.maxDepth(), policy.maxDepth()));
    }

    private static StreamingOutcome executeStreaming(AgentExecutionContext context, Agent subAgent,
                                                     String message, RunnableParams params,
                                                     Sinks.Many<AgentStreamEvent> parentSink) {
        String path = context.agentPath();
        String agentName = path.substring(path.lastIndexOf('/') + 1);
        SubAgentSource source = new SubAgentSource(agentName, context.executionId(), path);
        StringBuilder result = new StringBuilder();
        AtomicReference<String> status = new AtomicReference<>("unknown");
        subAgent.streamForResult(message, params)
                .doOnNext(event -> {
                    if (event instanceof AgentStreamEvent.Error) {
                        status.set("failed");
                    } else if (event instanceof AgentStreamEvent.Paused) {
                        status.set("paused");
                    } else if (event instanceof AgentStreamEvent.Complete
                            && "unknown".equals(status.get())) {
                        status.set("completed");
                    }
                })
                .map(event -> withSource(event, source))
                .doOnNext(parentSink::tryEmitNext)
                .filter(e -> e instanceof AgentStreamEvent.Text)
                .map(e -> ((AgentStreamEvent.Text) e).content())
                .doOnNext(result::append)
                .blockLast();
        return new StreamingOutcome(status.get(), result.toString());
    }

    private record StreamingOutcome(String status, String answer) {
    }

    private static BlockingOutcome executeBlocking(AgentExecutionContext context, Agent subAgent,
                                                    String message, RunnableParams params) {
        AgentResult agentResult = subAgent.callForResult(message, params);
        if (agentResult instanceof AgentResult.Completed c) {
            return new BlockingOutcome("completed", c.answer());
        }
        if (agentResult instanceof AgentResult.Failed f) {
            return new BlockingOutcome("failed", "SubAgent 执行失败：" + f.error());
        }
        if (agentResult instanceof AgentResult.Paused) {
            return new BlockingOutcome("paused",
                    "SubAgent 已暂停等待外部输入，委派场景无法继续（请关闭子代理的 HITL 拦截工具）");
        }
        return new BlockingOutcome("unknown", "SubAgent 执行异常：未知结果类型");
    }

    private record BlockingOutcome(String status, String answer) {
    }

    private static AgentStreamEvent withSource(AgentStreamEvent event, SubAgentSource fallback) {
        return switch (event) {
            case AgentStreamEvent.Thinking e -> new AgentStreamEvent.Thinking(
                    e.content(), preserveSource(e.source(), fallback));
            case AgentStreamEvent.Text e -> new AgentStreamEvent.Text(
                    e.content(), preserveSource(e.source(), fallback));
            case AgentStreamEvent.ToolStart e -> new AgentStreamEvent.ToolStart(
                    e.toolName(), e.toolCallId(), e.arguments(), preserveSource(e.source(), fallback));
            case AgentStreamEvent.ToolEnd e -> new AgentStreamEvent.ToolEnd(
                    e.toolName(), e.toolCallId(), e.result(), preserveSource(e.source(), fallback));
            case AgentStreamEvent.Paused e -> new AgentStreamEvent.Paused(
                    e.state(), preserveSource(e.source(), fallback));
            case AgentStreamEvent.Error e -> new AgentStreamEvent.Error(
                    e.code(), e.message(), e.detail(), preserveSource(e.source(), fallback));
            case AgentStreamEvent.Complete e -> new AgentStreamEvent.Complete(
                    e.totalPromptTokens(), e.totalCompletionTokens(),
                    null, null, preserveSource(e.source(), fallback));
        };
    }

    private static SubAgentSource preserveSource(SubAgentSource inner, SubAgentSource fallback) {
        if (inner == null) {
            return fallback;
        }
        if (inner.path() != null && inner.path().contains("/")) {
            return inner;
        }
        return new SubAgentSource(inner.agentName(), inner.subAgentId(),
                fallback.path() + "/" + inner.agentName());
    }

    private static void assertAllowed(Agent agent, String agentName, SubAgentPolicy policy,
                                      AgentExecutionContext parentContext) {
        int childDepth = parentContext.depth() + 1;
        int maxDepth = Math.min(parentContext.maxDepth(), policy.maxDepth());
        if (childDepth > maxDepth) {
            throw new IllegalArgumentException("SubAgent[" + agentName + "] 超过最大嵌套深度: " + maxDepth);
        }
        if (parentContext.containsAgent(agentName)) {
            throw new IllegalArgumentException("SubAgent[" + agentName + "] 检测到循环委派: " + parentContext.agentPath());
        }
        for (AgentTool tool : agent.getTools()) {
            if (tool.isSubAgent() && !policy.allowNested()) {
                throw new IllegalArgumentException("SubAgent[" + agentName + "] 不允许嵌套使用 SubAgentTool");
            }
            String toolDefName = tool.getToolDefinition().name();
            if (("AskUser".equals(toolDefName) || "ask_user".equals(toolDefName)) && !policy.allowAskUser()) {
                throw new IllegalArgumentException("SubAgent[" + agentName + "] 不允许使用 AskUser 工具");
            }
        }
    }

    private static void notify(AgentRunListener listener, Runnable action) {
        if (listener == null) {
            return;
        }
        try {
            action.run();
        } catch (Exception e) {
            log.warn("AgentRunListener 执行失败", e);
        }
    }

    /** 工具执行链中的父级 Sink 与参数，支持嵌套保存和恢复。 */
    public static class ContextHolder {
        private static final ThreadLocal<Sinks.Many<AgentStreamEvent>> SINK = new ThreadLocal<>();
        private static final ThreadLocal<RunnableParams> PARAMS = new ThreadLocal<>();

        public static Snapshot set(Sinks.Many<AgentStreamEvent> sink, RunnableParams params) {
            Snapshot previous = new Snapshot(SINK.get(), PARAMS.get());
            SINK.set(sink);
            PARAMS.set(params);
            return previous;
        }

        public static void restore(Snapshot snapshot) {
            if (snapshot == null) {
                clear();
                return;
            }
            SINK.set(snapshot.sink());
            PARAMS.set(snapshot.params());
        }

        public static Sinks.Many<AgentStreamEvent> getSink() {
            return SINK.get();
        }

        public static RunnableParams getParams() {
            return PARAMS.get();
        }

        public static void clear() {
            SINK.remove();
            PARAMS.remove();
        }

        public record Snapshot(Sinks.Many<AgentStreamEvent> sink, RunnableParams params) {
        }
    }

    public record SubAgentRequest(String message) {
    }
}
