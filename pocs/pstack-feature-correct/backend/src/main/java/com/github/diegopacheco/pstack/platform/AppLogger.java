package com.github.diegopacheco.pstack.platform;

import java.util.Map;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.MDC;
import org.slf4j.spi.LoggingEventBuilder;

public final class AppLogger {
    private static final String SERVICE = "pstack-library";
    private final Logger log;

    private AppLogger(Class<?> owner) {
        this.log = LoggerFactory.getLogger(owner);
    }

    public static AppLogger of(Class<?> owner) {
        return new AppLogger(owner);
    }

    public void info(String event, Map<String, Object> fields) {
        common(log.atInfo(), event, fields).log();
    }

    public void warn(String event, Map<String, Object> fields) {
        common(log.atWarn(), event, fields).log();
    }

    private LoggingEventBuilder common(LoggingEventBuilder builder, String event, Map<String, Object> fields) {
        return builder.setMessage(event)
                .addKeyValue("service", SERVICE)
                .addKeyValue(CorrelationId.KEY, MDC.get(CorrelationId.KEY))
                .addKeyValue(CorrelationId.PATH_KEY, MDC.get(CorrelationId.PATH_KEY))
                .addKeyValue("fields", fields);
    }
}
