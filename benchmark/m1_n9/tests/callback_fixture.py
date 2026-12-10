import importlib.util,json,os
from pathlib import Path
import shutil,sys,tempfile
root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('windows',root/'package/run_windows.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with tempfile.TemporaryDirectory(prefix='m1-callback-') as tmp:
    p=Path(tmp);(p/'ctl').mkdir();logs=p/'logs';logs.mkdir()
    os.environ.update(SLURM_JOB_ID='m1fixture'+str(os.getpid()),SRTCTL_ITERATION_PREFIX='m1',CONC_LIST='old')
    script=Path('/tmp')/('aria-agentx-'+os.environ['SLURM_JOB_ID']+'-m1')
    script.mkdir()
    try:
        (script/'srt_agentic.sh').write_text('echo "Phase profiling (profiling) started" >&2\nprintf "%s" "$CONC_LIST" > "'+str(p/'conc')+'"\nsleep 1.5\n')
        arms=[dict(name='B_'+str(i),concurrency=960,seconds=.3,groups={g:dict(SGLANG_DSA_PREFILL_H8='0',SGLANG_K31_IDX_R1210='',SGLANG_PP_F2_STATE='B') for g in ('1','2')}) for i in range(3)]
        manifest={'windows':[],'client_exports':[]}
        m.run_client(p,logs,arms,manifest,lambda:None)
        assert len(manifest['windows'])==3 and all(w['end']>w['start'] for w in manifest['windows'])
        assert manifest['profiling_markers'][0]['stream']=='stderr'
        assert (p/'conc').read_text()=='960'
        for g in ('1','2'):
            c=json.loads((p/'ctl'/('group'+g+'.json')).read_text());assert c['arm']=='B_2-drain' and c['SGLANG_PP_F2_STATE']=='B'
        print('M1_CALLBACK_FIXTURE_PASS')
    finally:shutil.rmtree(script)
