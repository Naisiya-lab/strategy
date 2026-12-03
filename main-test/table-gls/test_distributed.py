import tempfile,unittest
from pathlib import Path
from distributed import partition,result_path,save
from shard_runner import shard_rows
class Plan(unittest.TestCase):
 def test_completed_excluded_and_machine2_lists_exact(self):
  for n in range(1,24):
   with tempfile.TemporaryDirectory() as d:
    out=Path(d);rows=[{'id':str(i)} for i in range(n)]
    for row in rows[:5]:save(result_path(out,row),dict(id=row['id'],status='ok',answer='done'))
    if n>5:save(result_path(out,rows[5]),dict(id=rows[5]['id'],status='error',answer=''))
    completed,parts=partition(rows,out)
    self.assertEqual(completed,[str(i) for i in range(min(5,n))])
    flat=sum(parts,[])
    self.assertEqual(set(flat),{r['id'] for r in rows[5:]});self.assertEqual(len(flat),len(set(flat)))
    lists=parts[1:];interleaved=[p[j] for j in range(max(map(len,lists),default=0)) for p in lists if j<len(p)]
    self.assertEqual(shard_rows(interleaved,2),lists)
if __name__=='__main__':unittest.main()
