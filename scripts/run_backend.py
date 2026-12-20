from pathlib import Path
import argparse
import sys
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the single-process local IDM API")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--serve-ui", action="store_true", help="Serve compiled frontend/dist from the same process")
    parser.add_argument("--demo", action="store_true", help="Use an isolated temporary synthetic showcase database")
    parser.add_argument("--reload", action="store_true", help="Development only: reload source changes")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.demo:
        import os
        from scripts.seed_demo_showcase import default_demo_db_path, seed_isolated_demo_database
        from src.hyh import db

        demo_db = default_demo_db_path()
        os.environ["IDM_DB_PATH"] = str(demo_db)
        os.environ["IDM_DEMO_MODE"] = "1"
        db.DB_PATH = demo_db
        seed_isolated_demo_database(demo_db, force_reset=True)
    if args.serve_ui:
        import os

        os.environ["IDM_SERVE_FRONTEND"] = "1"
        existing = os.environ.get(
            "IDM_FRONTEND_ORIGINS",
            "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:4173,http://localhost:4173",
        )
        unified = f"http://127.0.0.1:{args.port},http://localhost:{args.port}"
        os.environ["IDM_FRONTEND_ORIGINS"] = f"{existing},{unified}"
    uvicorn.run("src.backend_api.app:app", host="127.0.0.1", port=args.port, reload=args.reload, proxy_headers=False)
