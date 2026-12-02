"""Keep full-size production charts explicit about memory and phase progress."""
from pathlib import Path

p=Path(__file__).with_name('pbs_six_dashboard.html');s=p.read_text(encoding='utf8')
s=s.replace("line('state_gib','Compressed host state'),line('gpu_gib','GPU tensors')",
            "line('state_gib','Stored host state'),line('pinned_gib','Reserved pinned slabs'),line('gpu_gib','GPU tensors')")
s=s.replace("line('pair','Pair'),line('trips','Trips')", "line('pair','Pair'),line('two_pair','Two pair'),line('trips','Trips')")
s=s.replace("Global update ${s.update??s.updates??0}; growth", "Global update ${s.update??s.updates??0}; phase ${s.phase_update??0}/${s.phase_updates??'?'}; growth")
s=s.replace("${n(s.edges/1e6,2)}M real edges. Recent", "${n(s.edges/1e6,2)}M real edges. Disk free ${n(s.disk_free_gib,1)} GiB. Recent")
s=s.replace('<section><h2>Validation history</h2>', '<section><details><summary><strong>Validation history — expand checks and earlier failed prototypes</strong></summary>')
s=s.replace('<tbody id="checks"></tbody></table></div></section>', '<tbody id="checks"></tbody></table></div></details></section>')
s=s.replace("margin:{l:80,r:20,t:48,b:58}", "margin:{l:80,r:20,t:48,b:90}")
s=s.replace("legend:{orientation:'h'}", "legend:{orientation:'h',y:-.30,x:0}")
s=s.replace("excludes growth scoring and page materialization.", "uses recent speed and excludes growth scoring, future slowdown from extra edges, and page materialization.")
old="(s.stage||'No worker event').replaceAll('_',' ')"
new="(['state_recovery','replay_child_storage'].includes(s.stage)?`Recovering ${s.partition??0}/${s.partitions??165}`:s.stage==='stream_half_pass'?`Update ${s.update+1}: P${s.seat+1}, batch ${s.batch}/${s.batches}`:(s.stage||'No worker event').replaceAll('_',' '))"
s=s.replace(old,new)
p.write_text(s,encoding='utf8')
