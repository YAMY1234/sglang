"""mkprompts.py CORPUS OUT_PREFIX: TOOLS16 agentx prompt pack for tp4mb (MB_PROMPTS=agentx). Runs in the V6f container
(tokenizer at /model). Writes OUT_PREFIX.u32 (corpus token ids, uint32) and OUT_PREFIX.json (n, the chat-template
prefix / suffix ids around one user message, corpus and tokenizer sha). Atomic: tmp files renamed at the end."""
import array
import hashlib
import json
import os
import sys

from transformers import AutoTokenizer

corpus, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained('/model')
text = open(corpus, encoding='utf-8').read()
ids = array.array('I')
step = 200_000  # chunk on file boundaries so no token straddles a cut
parts, cur = [], []
for blk in text.split('</file>\n'):
    cur.append(blk + '</file>\n')
    if sum(map(len, cur)) > step:
        parts.append(''.join(cur))
        cur = []
parts.append(''.join(cur))
for p in parts:
    ids.extend(tok(p, add_special_tokens=False)['input_ids'])
mark = '⁣BODY⁣'
msgs = [{'role': 'system', 'content': 'You are a coding agent working in this repository.'},
        {'role': 'user', 'content': mark}]
r = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
pre_t, suf_t = r.split(mark)
tsha = hashlib.sha256()
for f in sorted(os.listdir('/model')):
    if f.startswith('tokenizer') or f in ('vocab.json', 'merges.txt', 'chat_template.jinja'):
        tsha.update(f.encode() + open(os.path.join('/model', f), 'rb').read())
meta = dict(n=len(ids), prefix=tok(pre_t, add_special_tokens=False)['input_ids'],
            suffix=tok(suf_t, add_special_tokens=False)['input_ids'],
            corpus_sha=hashlib.sha256(text.encode()).hexdigest()[:16], tokenizer_sha=tsha.hexdigest()[:16],
            template=r.replace(mark, '<BODY>'))
with open(out + f'.u32.tmp{os.getpid()}', 'wb') as f:
    ids.tofile(f)
with open(out + f'.json.tmp{os.getpid()}', 'w') as f:
    json.dump(meta, f)
os.replace(out + f'.u32.tmp{os.getpid()}', out + '.u32')
os.replace(out + f'.json.tmp{os.getpid()}', out + '.json')
print('pack', out, 'tokens', len(ids), 'prefix', len(meta['prefix']), 'suffix', len(meta['suffix']))
