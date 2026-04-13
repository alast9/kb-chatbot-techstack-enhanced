"""
observability/otel_setup.py — OpenTelemetry tracing setup.

Exports traces via OTLP to Azure Monitor or a managed OTel collector on Azure.
Auto-instruments urllib/requests so capability module HTTP calls (Neo4j, ES,
Dremio REST API) automatically produce child spans with W3C traceparent headers.

Required env vars (all optional — omit for no-op tracer):
  OTEL_EXPORTER_OTLP_ENDPOINT   e.g. https://otel-collector.example.com:4317
  OTEL_EXPORTER_OTLP_HEADERS    e.g. api-key=<azure-monitor-ingestion-key>
  OTEL_SERVICE_NAME             defaults to 'kb-chatbot'
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("observability.otel")


def setup_otel():
    """
    Configure OpenTelemetry SDK with OTLP exporter.
    Returns a Tracer (no-op if OTEL not configured or setup fails).
    """
    from opentelemetry import trace

    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    if not otlp_endpoint:
        log.info("OTel tracing disabled (OTEL_EXPORTER_OTLP_ENDPOINT not set)")
        return trace.get_tracer("kb-chatbot")

    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

        service_name = os.getenv("OTEL_SERVICE_NAME", "kb-chatbot")
        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)

        headers = {}
        raw_headers = os.getenv("OTEL_EXPORTER_OTLP_HEADERS", "")
        if raw_headers:
            for pair in raw_headers.split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    headers[k.strip()] = v.strip()

        exporter = OTLPSpanExporter(endpoint=otlp_endpoint, headers=headers)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)

        # Auto-instrument urllib and requests so capability HTTP calls get child spans
        try:
            from opentelemetry.instrumentation.requests import RequestsInstrumentor
            RequestsInstrumentor().instrument()
        except ImportError:
            pass

        log.info("OTel tracing enabled (endpoint=%s, service=%s)", otlp_endpoint, service_name)
        return trace.get_tracer(service_name)

    except Exception as e:
        log.warning("OTel setup failed: %s — continuing without tracing", e)
        from opentelemetry import trace
        return trace.get_tracer("kb-chatbot")


def get_tracer():
    """Convenience accessor — returns the active tracer (may be no-op)."""
    from opentelemetry import trace
    return trace.get_tracer("kb-chatbot")
