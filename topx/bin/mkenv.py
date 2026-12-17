"""mkenv.py OUT FOV HEADER EXTRA_KEYS ARMS_JSON [REPS] [PROF] [BLOCK]: one-arm (g+A) env from c1v3.env."""
import re, sys
out, fov, header, extra, arms = sys.argv[1:6]
reps = sys.argv[6] if len(sys.argv) > 6 else '8'
prof = sys.argv[7] if len(sys.argv) > 7 else '0'
block = sys.argv[8] if len(sys.argv) > 8 else ''
s = open('c1v3.env').read()
s = re.sub(r"MB_FOV='[^']*'", f"MB_FOV='{fov}'", s)
s = re.sub(r"MB_REPS='[^']*'", f"MB_REPS='{reps}'", s)
s = re.sub(r"MB_PROF_STEPS='[^']*'", f"MB_PROF_STEPS='{prof}'", s)
base = re.search(r"MB_ENV_A='([^']*)'", s).group(1)
env = base + (';' + extra if extra else '') + (f';SGLANG_Q38_AB_BLOCK={block}' if block else '') + (f';SGLANG_Q38_AB_ARMS={arms}' if arms != '-' else '')
s = re.sub(r"MB_ENV_A='[^']*'", lambda m: f"MB_ENV_A='{env}'", s)
lines = s.split('\n'); lines[0] = '# ' + header
open(out, 'w').write('\n'.join(lines))
