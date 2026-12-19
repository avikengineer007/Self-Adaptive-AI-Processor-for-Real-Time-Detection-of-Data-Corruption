FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ca-certificates \
    python3 \
    python3-pip \
    python3-dev \
    verilator \
    yosys \
    make \
    autoconf \
    flex \
    bison \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/sapu-rtl
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY . .

CMD ["make", "all"]
