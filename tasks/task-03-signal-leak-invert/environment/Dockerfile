FROM python:3.12-slim

RUN useradd -m -s /bin/bash agent \
    && mkdir -p /app /opt/probe_runtime /logs/verifier \
    && chown agent:agent /app \
    && chmod 1777 /logs/verifier

COPY probe_runtime/ /opt/probe_runtime/

RUN printf '#!/bin/sh\nexec python3 /opt/probe_runtime/probe_cli.py "$@"\n' > /usr/local/bin/env-probe \
    && chmod 0755 /usr/local/bin/env-probe \
    && chmod 0755 /opt/probe_runtime /opt/probe_runtime/probe_cli.py \
    && chmod 0644 /opt/probe_runtime/engine.py /opt/probe_runtime/probe_levels.json

WORKDIR /app
USER agent

CMD ["sleep", "infinity"]
