"""Run a separate smoke cohort before evaluation; never gate on accuracy."""
import json
import subprocess
import sys
from pathlib import Path
from tool_loop_runtime import runner

BASE = Path(__file__).resolve().parent

def smoke_errors(rows, root):
    failures=[]
    for row in rows:
        path=root/'samples'/row['id']/'result.json'
        if not path.exists():
            failures.append(row['id']+': missing result'); continue
        r=json.loads(path.read_text(encoding='utf8'))
        if r.get('communication_error') or r.get('strategy_maintenance_pending'):
            failures.append(row['id']+': execution/maintenance incomplete')
        if r.get('strategy_memory',{}).get('status') != 'candidate':
            failures.append(row['id']+': strategy maintenance did not complete')
    return failures

def main():
    code=subprocess.call([sys.executable,'-X','utf8','-u',str(BASE/'run_eval.py'),'--smoke'])
    if code: return code
    rows=json.loads((BASE.parent/'smoke.json').read_text(encoding='utf8'))
    failures=smoke_errors(rows,runner.run_root('qwen37_flash_smoke3_v26'))
    if failures:
        print('Smoke incomplete; evaluation NOT started:',*failures,sep='\n')
        return 1
    print('Smoke execution and maintenance complete; starting independent 1000-sample empty-memory run.',flush=True)
    return subprocess.call([sys.executable,'-X','utf8','-u',str(BASE/'run_eval.py')])

if __name__=='__main__': raise SystemExit(main())
