"""Grade one task directory on a workspace: python evals/quickgrade.py <task_id> <ws>   (development helper)"""
import importlib.util, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
t = Path(__file__).parent / "tasks" / sys.argv[1]
spec = importlib.util.spec_from_file_location("g", t / "grade.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print(json.dumps(m.grade(Path(sys.argv[2]), t), indent=1))
