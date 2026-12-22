FROM python:3.11-slim-bookworm

# 安裝 Java Runtime（PySpark 必需）、procps 與中文字型（Matplotlib 顯示中文）
RUN apt-get update && apt-get install -y --no-install-recommends \
    default-jre-headless \
    procps \
    fonts-wqy-zenhei \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/default-java \
    PYSPARK_PYTHON=python3 \
    PYSPARK_DRIVER_PYTHON=python3 \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp \
    PYTHONUNBUFFERED=1

# Hugging Face Spaces 預設以 UID 1000 執行容器
RUN useradd -m -u 1000 user \
    && mkdir -p /app /tmp/matplotlib \
    && chown -R user:user /app /tmp/matplotlib

WORKDIR /app

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .

USER user

EXPOSE 7860

# 使用 -w 1 避免啟動多個 Spark JVM 佔用記憶體；--timeout 180 確保首次啟動 Spark 不會逾時
CMD ["gunicorn", "-w", "1", "--threads", "4", "--timeout", "180", "-b", "0.0.0.0:7860", "app:app"]