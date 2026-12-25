FROM debian:trixie-slim
COPY lemonade-server_*.deb lemonade-engines-p100_*.deb /pk/
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates /pk/*.deb && rm -rf /pk /var/lib/apt/lists/*
ENV LEMONADE_ADAPTERS_DIR=/opt/lemonade-p100/adapters HOME=/var/lib/lemonade
USER lemonade
WORKDIR /var/lib/lemonade
EXPOSE 13305
# 0.0.0.0 is inside the container only; "docker run -p 127.0.0.1:13305:13305" keeps it on this machine
CMD ["lemond", "--host", "0.0.0.0", "--no-broadcast"]
