import json, sys
def load(p, arm):
    return {d['i']: d for d in map(json.loads, (l for l in open(p) if l.startswith('{'))) if d.get('kind') == 'greedy' and d.get('arm') == arm}
s = load(sys.argv[1], 'g+A'); h = load(sys.argv[2], 'g+A')
for i in sorted(s):
    a, b = s[i], h[i]
    fd = next((t for t, (x, y) in enumerate(zip(a['ids'], b['ids'])) if x != y), len(a['ids']))
    dl = [abs(x - y) for x, y in zip(a['lp'][:fd], b['lp'][:fd])]
    print(i, 'n', len(a['ids']), 'fd', fd, 'S', a['ids'][fd:fd+1], [round(v, 4) for v in a['lp'][max(0, fd-1):fd+1]], 'H', b['ids'][fd:fd+1], [round(v, 4) for v in b['lp'][max(0, fd-1):fd+1]], 'max|dlp| pre', round(max(dl), 5) if dl else None, 'keys', sorted(a)[:12])
