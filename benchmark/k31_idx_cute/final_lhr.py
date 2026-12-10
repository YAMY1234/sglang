import os,sys,subprocess
os.environ.update(IDX_FAST='1',IDX_PACKED='0',IDX_SCORE_MODULE='cutedsl_prefill_indexer',IDX_SELECTOR_MODULE='cute_indexer_select_packedcmp',IDX_SELECTOR_THREADS='128',IDX_SELECTOR_LOADS='8')
for cmd in [
 ['public_api_check.py'],
 ['bench.py','--shapes','L1,'+','.join('f%02d'%i for i in range(1,15))+',small,short','--check-only'],
 ['bench.py','--shapes','ties','--kind','ties','--check-only'],
 ['capture_check.py','--compare-original']
]:
 print('RUN',cmd,flush=True)
 p=subprocess.run([sys.executable,'-u']+cmd)
 print('EXIT',p.returncode,cmd,flush=True)
 if p.returncode:sys.exit(p.returncode)
