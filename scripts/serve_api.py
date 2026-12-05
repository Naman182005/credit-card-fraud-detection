import argparse
import importlib.util
import logging
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the fraud detection API.")
    parser.add_argument("--host", default=os.getenv("FRAUD_API_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("FRAUD_API_PORT", "8000")))
    parser.add_argument("--fallback", action="store_true", help="Force the Starlette fallback server.")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    if not arguments.fallback and importlib.util.find_spec("fastapi"):
        from app.api.main import app

        print(f"FastAPI server. Interactive documentation: http://127.0.0.1:{arguments.port}/docs")
    else:
        from app.api.fallback import create_fallback_app

        app = create_fallback_app()
        print("Starlette fallback server (no /docs page). Install fastapi for the full API.")
    uvicorn.run(app, host=arguments.host, port=arguments.port)


if __name__ == "__main__":
    main()
