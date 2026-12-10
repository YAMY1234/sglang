import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import broker
p=json.loads(Path(sys.argv[1]).read_text())
command=p['commands'][int(sys.argv[2])]
raise SystemExit(broker.run(command['argv'],None,None).returncode)
