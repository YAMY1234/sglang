"""Acknowledge the lead's 18:47 PT cancellation before any c1100 dispatch."""
from pathlib import Path
import datetime
import json

run = Path(__file__).resolve().parents[2] / 'runs/c1024-attempt3'
receipt = dict(state='CANCELLED_BY_LEAD_BEFORE_LAUNCH',
               utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(run / 'w2-cancelled-by-lead.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(receipt['state'],flush=True)
