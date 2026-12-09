package com.github.diegopacheco.modelgraph.logging;

import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.MDC;

public final class AppLogger {

    private static final String SERVICE = "spring-ai-model-graph-agent";

    private final Logger log;

    private AppLogger(Class<?> owner) {
        this.log = LoggerFactory.getLogger(owner);
    }

    public static AppLogger of(Class<?> owner) {
        return new AppLogger(owner);
    }

    public void info(String event, Map<String, Object> fields) {
        log.atInfo().setMessage(event).addKeyValue("service", SERVICE)
                .addKeyValue(CorrelationId.KEY, MDC.get(CorrelationId.KEY)).addKeyValue("path", MDC.get("path"))
                .addKeyValue("fields", fields).log();
    }

    public void error(String event, Throwable cause, Map<String, Object> fields) {
        log.atError().setMessage(event).addKeyValue("service", SERVICE)
                .addKeyValue(CorrelationId.KEY, MDC.get(CorrelationId.KEY)).addKeyValue("path", MDC.get("path"))
                .addKeyValue("fields", fields).setCause(cause).log();
    }
}
