import subprocess
import time
import os
import sys

def run_system():
    """
    Runs both the FastAPI backend and the React frontend.
    """
    # Paths
    root_dir = os.path.dirname(os.path.abspath(__file__))
    frontend_dir = os.path.join(root_dir, "frontend", "frontend-react")

    print("🚀 Starting System...")

    processes = []

    try:
        # 1. Start Backend (Uvicorn)
        print("🔹 Launching Backend (Uvicorn)...")
        # Using sys.executable ensures we use the active virtual environment's python
        backend_process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "main:app", "--reload"],
            cwd=root_dir,
            shell=False
        )
        processes.append(backend_process)

        # 2. Start Frontend (Vite)
        print("🔹 Launching Frontend (Vite)...")
        # On Windows, npm is usually npm.cmd
        npm_cmd = "npm.cmd" if os.name == 'nt' else "npm"
        
        frontend_process = subprocess.Popen(
            [npm_cmd, "run", "dev"],
            cwd=frontend_dir,
            shell=False
        )
        processes.append(frontend_process)

        print("\n✅ System Running! Press Ctrl+C to stop both servers.\n")

        # Keep the script running to monitor processes
        while True:
            time.sleep(1)
            # Check if any process has exited unexpectedly
            if backend_process.poll() is not None:
                print("❌ Backend process exited unexpectedly.")
                break
            if frontend_process.poll() is not None:
                print("❌ Frontend process exited unexpectedly.")
                break

    except KeyboardInterrupt:
        print("\n🛑 Stopping System...")
    finally:
        # Terminate all processes
        for p in processes:
            if p.poll() is None: # If still running
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        print("👋 System Stopped.")

if __name__ == "__main__":
    run_system()
