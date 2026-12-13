FROM node:22-alpine AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim AS prompt-index
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
COPY api/app/prompt_index_builder.py ./prompt_index_builder.py
COPY scripts/build_prompt_index.py ./build_prompt_index.py
COPY api/app/prompt_data/danbooru_tags_full_zh.csv ./prompt_data/danbooru_tags_full_zh.csv
COPY api/app/prompt_data/builtin_prompt_zh.json ./prompt_data/builtin_prompt_zh.json
RUN python build_prompt_index.py \
      --csv /build/prompt_data/danbooru_tags_full_zh.csv \
      --builtin /build/prompt_data/builtin_prompt_zh.json \
      --output /build/prompt_index.sqlite

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/api LORA_FIZGIG_ALLOW_LAN=1 \
    PROMPT_LIBRARY_BACKEND=sqlite \
    PROMPT_LIBRARY_SQLITE_PATH=/app/api/app/prompt_data/prompt_index.sqlite \
    PROMPT_LIBRARY_SQLITE_IMMUTABLE=1
WORKDIR /app
COPY requirements.lock ./
COPY LICENSE ./LICENSE
COPY docs/licenses/ ./licenses/
RUN pip install --no-cache-dir -r requirements.lock
COPY packages/studio-client/ ./packages/studio-client/
RUN pip install --no-cache-dir --no-deps ./packages/studio-client
COPY api/ ./api/
RUN python -m compileall -q /app/api
COPY --from=prompt-index --chmod=444 /build/prompt_index.sqlite ./api/app/prompt_data/prompt_index.sqlite
COPY scripts/ ./scripts/
COPY migrations/ ./migrations/
COPY alembic.ini ./
COPY --from=web /web/dist ./web/dist
RUN python scripts/build_prompt_index.py --verify-only \
      --csv /app/api/app/prompt_data/danbooru_tags_full_zh.csv \
      --builtin /app/api/app/prompt_data/builtin_prompt_zh.json \
      --output /app/api/app/prompt_data/prompt_index.sqlite
RUN groupadd -g 10001 studio && useradd -u 10001 -g studio -d /data studio && mkdir /data && chown studio:studio /data
USER studio
EXPOSE 8788
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8788","--no-access-log"]
