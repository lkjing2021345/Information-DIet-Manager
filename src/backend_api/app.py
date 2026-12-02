"""
统一后端入口（语义化命名）：
- 启动器入口：python scripts/run_backend.py
- 模块入口：python -m src.backend_api.app（默认单进程、无热重载，遵守数据库文件锁约定）
- 实际实现位于 src.hyh.app
"""

from src.hyh.app import app  # noqa: F401


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.backend_api.app:app", host="127.0.0.1", port=8000, reload=False, proxy_headers=False)
