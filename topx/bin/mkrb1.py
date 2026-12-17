"""mkrb1.py (TOPX8 12-17 06:5x): overlay-base verification rb1, B1 form (tp4g1.py: G1c 16 greedy ids + logprobs, then 10
timing reps at 93k), all boots on m11.env MB_ENV_A (= M11 served, FG unset). Arms (separate boots, rb1run.sh order
img, ovla, ovlb, ovla, img):
- img : official M11 image sglang-f13-rubin-b390a5f.sqsh, no overlay (= F13F f13o-img-b390a5f-r10.env).
- ovla: same image + topx/ovl/stk36i-70f32284 (3 files = fork q38fn-rubin-topx8-i36 = b390a5fd + QSA11 FG cd83ea56).
        The new image-base form for stk36+ A/Bs. Pred |ovla - img| < 0.004.
- ovlb: V6f image + topx/ovl/m11f-bf5c7bc9 (129 files = every V6f..b390a5fd python file, sha1 = b390a5fd). Diagnostic:
        ~img -> the old offset (-0.0103 img - stk35c) is the 31 V6g python files; ~ old stk35c level -> it is the image."""
C = '/home/yangminl/Documents/Projects/current/q38fn-rubin-solis/'
Y = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/'
IMG = '/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-solis/img/sglang-f13-rubin-b390a5f.sqsh'
src = [l for l in open(C + 'f13f/items/f13o-img-b390a5f-r10.env').read().splitlines() if l and not l.startswith('#')]
m11 = [l for l in open(C + 'topx/items/m11.env') if l.startswith('MB_ENV_A=')][0].strip()
assert [l for l in src if l.startswith('MB_ENV_A=')] == [m11]
arms = {'img': {'MB_IMG': IMG, 'MB_FOV': Y + 'f13f/ovl/none'},
        'ovla': {'MB_IMG': IMG, 'MB_FOV': Y + 'topx/ovl/stk36i-70f32284'},
        'ovlb': {'MB_FOV': Y + 'topx/ovl/m11f-bf5c7bc9'}}
for a, sets in arms.items():
    body = [l for l in src if l.split('=', 1)[0] not in ('MB_IMG', 'MB_FOV')]
    hdr = [f'# TOPX8 rb1-{a} (12-17 06:5x): overlay-base check, B1 form, m11.env MB_ENV_A. Generator topx/bin/mkrb1.py.']
    open(C + f'topx/items/rb1-{a}.env', 'w').write('\n'.join(hdr + body + [f"{k}='{v}'" for k, v in sets.items()]) + '\n')
print('ok')
