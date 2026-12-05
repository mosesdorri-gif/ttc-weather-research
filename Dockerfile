FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir ".[api]"
ENV TTC_WEATHER_CACHE=/tmp/ttc_weather_cache \
    MALLOC_ARENA_MAX=2 \
    MALLOC_TRIM_THRESHOLD_=65536 \
    ARROW_DEFAULT_MEMORY_POOL=system
EXPOSE 8000
CMD ["sh", "-c", "uvicorn ttc_weather.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
