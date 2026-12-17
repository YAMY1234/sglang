"""mkreg.py PREV_ENV OUT FOV HEADER ADD_KEYS (run in topx/items; TOPX3): 2-boot registration env (MB_ARMS g+A,g+B).
B = PREV_ENV's MB_ENV_A (the previous stack full), A = B + ADD_KEYS (';'-separated, '-' for none), MB_FOV = FOV.
Everything else (CFG, REPS 4, PROF 12, ISL/OSL) is copied from PREV_ENV, which must itself be a registration env."""
import re
import sys

prev, out, fov, header, add = sys.argv[1:6]
s = open(prev).read()
assert "MB_ARMS='g+A,g+B'" in s and "MB_REPS='4'" in s, 'PREV_ENV is not a 2-boot registration env'
b = re.search(r"MB_ENV_A='([^']*)'", s).group(1)
assert 'SGLANG_Q38_AB_ARMS' not in b, 'PREV_ENV A carries q38_ab arms'
a = b + ('' if add == '-' else ';' + add)
for k in a.split(';')[len(b.split(';')):]:
    assert k.split('=')[0] not in b, f'{k} already in B'
s = re.sub(r"MB_FOV='[^']*'", f"MB_FOV='{fov}'", s)
s = re.sub(r"MB_ENV_A='[^']*'", lambda m: f"MB_ENV_A='{a}'", s)
s = re.sub(r"MB_ENV_B='[^']*'", lambda m: f"MB_ENV_B='{b}'", s)
lines = s.split('\n')
lines[0] = '# ' + header
open(out, 'w').write('\n'.join(lines))
print('A keys', len(a.split(';')), 'B keys', len(b.split(';')), 'FOV', fov)
