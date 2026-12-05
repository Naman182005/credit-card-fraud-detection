import importlib.util
import os
import subprocess
import sys
import time

from src.config import PROJECT_ROOT, load_config, model_directory


def main() -> int:
    if not (model_directory(load_config()) / "final_model.joblib").is_file():
        print("No trained model found. Run train.bat or ./train.sh first.")
        return 1
    api_port = os.getenv("FRAUD_API_PORT", "8000")
    dashboard_port = os.getenv("FRAUD_DASHBOARD_PORT", "8501")
    commands = [[sys.executable, "-m", "scripts.serve_api"]]
    print(f"API: http://127.0.0.1:{api_port}")
    if importlib.util.find_spec("streamlit"):
        commands.append(
            [sys.executable, "-m", "streamlit", "run", "app/dashboard/streamlit_app.py", "--server.port", dashboard_port]
        )
        print(f"Dashboard: http://127.0.0.1:{dashboard_port}")
    else:
        print("Streamlit is not installed, so only the API is starting.")
    print("Press Ctrl+C to stop.", flush=True)
    processes = [subprocess.Popen(command, cwd=PROJECT_ROOT) for command in commands]
    try:
        while all(process.poll() is None for process in processes):
            time.sleep(1)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
