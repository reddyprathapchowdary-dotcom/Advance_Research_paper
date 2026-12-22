import runpy
from pathlib import Path

project_root = Path(__file__).resolve().parent
runpy.run_path(str(project_root / "frontend" / "app.py"), run_name="__main__")
