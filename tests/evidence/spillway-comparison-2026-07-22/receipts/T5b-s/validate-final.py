#!/usr/bin/env python3
import hashlib,json,math,re,statistics,subprocess,time
from pathlib import Path
root=Path('/home/user/spillway397/evidence/T5b-s')
plan=json.load(open(root/'placement.json')); own=json.load(open(root/'tensor-ownership.json')); model=json.load(open(root/'preflight/model-rehash.json'))
assert model['all_parts_ok'] and model['source_set_ok'] and len(model['parts'])==7 and model['total_bytes']==240590681792
assert own['coverage']=={'expected':180,'observed':180,'unique':180,'gaps':0,'overlaps':0} and plan['conservation_ok'] and plan['total_bytes']==234042163200
expected_tg=[846,198,3710,369,279,6463,1881,264,2972,66,44510,46011,332,321,264,2972,75561,8502,43030,46011,332,303,60067,1068,29895,30,79091,279,6463,1608,279,2614]

def analyze(group):
 ev=root/group; w=ev/'worker-copy'; summ=json.load(open(ev/'summary.json')); assert summ['group']==group and len(summ['repetitions'])==5 and summ['tokens_stable']
 expected_prompt=512 if group=='pp' else 1; expected_pred=1 if group=='pp' else 32; expected_tokens=[220] if group=='pp' else expected_tg; metric='prompt_per_second' if group=='pp' else 'predicted_per_second'
 vals=summ['values']; assert len(vals)==5 and all(math.isfinite(x) and x>0 for x in vals); assert abs(summ['mean']-statistics.mean(vals))<1e-12 and abs(summ['sample_sd']-statistics.stdev(vals))<1e-12
 valid=[]
 for name in ['warmup']+[f'r{i}' for i in range(1,6)]:
  v=json.load(open(ev/f'{name}.validation.json')); t=v['timings']; req=json.load(open(ev/'request.json'))
  assert v['ok'] and v['tokens']==expected_tokens and t['prompt_n']==expected_prompt and t['cache_n']==0 and t['predicted_n']==expected_pred
  assert req['cache_prompt'] is False and req['return_tokens'] is True and req['stream'] is False and req['seed']==42 and req['temperature']==0 and req['top_k']==1 and req['ignore_eos'] is True
  valid.append(v)
 assert (ev/'error-scan.txt').stat().st_size==0 and (ev/'status.txt').read_text().strip()=='SESSION_OK'
 ph=[json.loads(x) for x in open(ev/'head-phases.jsonl')]; pd={x['label']:x for x in ph}
 def netdelta(a,b): return {k:pd[b]['net'][k]-pd[a]['net'][k] for k in pd[a]['net']}
 load_elapsed=(pd['ready_after_load']['epoch_ns']-pd['pre_head_launch']['epoch_ns'])/1e9; load_net=netdelta('pre_head_launch','ready_after_load'); assert load_net['tx_bytes']>100_000_000_000 and load_net['rx_errors']==load_net['tx_errors']==0
 request_net={name:netdelta(f'before_{name}',f'after_{name}') for name in ['warmup']+[f'r{i}' for i in range(1,6)]}
 total_net=netdelta('pre_head_launch','steady_complete'); assert total_net['rx_errors']==total_net['tx_errors']==0
 wr=[json.loads(x) for x in open(w/'worker-sampler.jsonl')]
 def kb(v): return int(v.split()[0]) if v else 0
 max_rss=max(kb((r.get('process') or {}).get('status',{}).get('VmRSS')) for r in wr); max_swap=max(kb((r.get('process') or {}).get('status',{}).get('VmSwap')) for r in wr)
 gpu_samples=sorted({r['gpu'] for r in wr if 'gpu' in r}); assert max_swap==0 and gpu_samples==['0, 5, 16265, 0']
 def nearest(ns): return min(wr,key=lambda r:abs(r['epoch_ns']-ns))
 aligned={}
 phase_pairs={'load':('pre_head_launch','ready_after_load'),'warmup':('before_warmup','after_warmup'),**{f'r{i}':(f'before_r{i}',f'after_r{i}') for i in range(1,6)}}
 for name,(a,b) in phase_pairs.items():
  x,y=nearest(pd[a]['epoch_ns']),nearest(pd[b]['epoch_ns']); xp=x['process'] or {}; yp=y['process'] or {}
  aligned[name]={'start_offset_s':(x['epoch_ns']-pd[a]['epoch_ns'])/1e9,'end_offset_s':(y['epoch_ns']-pd[b]['epoch_ns'])/1e9,'net_delta':{k:y['net'][k]-x['net'][k] for k in x['net']},'cpu_ticks':(yp.get('utime_ticks',0)+yp.get('stime_ticks',0))-(xp.get('utime_ticks',0)+xp.get('stime_ticks',0))}
 resources=['loaded','warmup','r1','r2','r3','r4','r5','final']; head_swaps=[]; gpu_rows={}
 for label in resources:
  text=(ev/f'resource-{label}.txt').read_text(); m=re.search(r'^VmSwap:\s+(\d+) kB$',text,re.M); assert m; head_swaps.append(int(m.group(1)))
  gpu_rows[label]=[list(map(int,m.groups())) for m in re.finditer(r'^([01]), Tesla V100-PCIE-16GB, (\d+), (\d+), (\d+), (\d+)$',text,re.M)]
 assert max(head_swaps)==0 and all(len(x)==2 for x in gpu_rows.values())
 def vmvals(path):
  text=path.read_text(); return {k:int(v) for k,v in re.findall(r'^(pgmajfault|pswpin|pswpout) (\d+)$',text,re.M)}
 vm0=vmvals(ev/'preflight.txt'); vm1=vmvals(ev/'resource-final.txt'); vm_delta={k:vm1[k]-vm0[k] for k in vm0}
 placement=(ev/'placement-log.txt').read_text(); assert 'CUDA0 model buffer size = 13129.03 MiB' in placement and 'CUDA1 model buffer size = 11952.00 MiB' in placement and 'model buffer size = 101232.00 MiB' in placement
 cleanup=(ev/'cleanup.txt').read_text(); wcleanup=(w/'worker-cleanup.txt').read_text(); assert 'server_wait_rc=0' in cleanup and 'rpc_exit=143' in wcleanup
 postgpu=[x.split(',') for x in (ev/'gpu-post-shutdown.csv').read_text().splitlines()]; assert [int(x[1]) for x in postgpu]==[5,5]
 cgroup=(w/'no-swap-cgroup.txt').read_text(); assert 'memory.swap.max=0' in cgroup and 'memory.swap.current=0' in cgroup
 assert re.search(r'local cache\s+: n/a',(w/'rpc.log').read_text())
 rtts={k:json.load(open(ev/f'rtt-{k}.json')) for k in ('pre-run','post-run')}; assert all(x['rc']==0 and x['received']==10 and x['packet_loss_percent']==0 for x in rtts.values())
 readiness=int(re.search(r'ready_seconds=(\d+)',(ev/'readiness.txt').read_text()).group(1))
 return {'group':group,'warmup_rate':valid[0]['timings'][metric],'measured_rates':vals,'n':5,'mean_tok_s':summ['mean'],'sample_sd_tok_s':summ['sample_sd'],'prompt_n':expected_prompt,'predicted_n':expected_pred,'cache_n':[v['timings']['cache_n'] for v in valid],'tokens':expected_tokens,'tokens_stable':True,'request_controls':json.load(open(ev/'request.json')),'readiness_poll_seconds':readiness,'load_elapsed_s':load_elapsed,'load_head_net_delta':load_net,'total_head_net_delta':total_net,'request_head_net_delta':request_net,'worker_aligned':aligned,'worker_samples':len(wr),'worker_max_rss_kb':max_rss,'worker_max_swap_kb':max_swap,'head_max_vmswap_kb':max(head_swaps),'p100_samples':gpu_samples,'head_gpu_rows':gpu_rows,'vmstat_delta':vm_delta,'runtime_model_buffers':{'CUDA0_MiB':13129.03,'CUDA1_MiB':11952.00,'RPC0_MiB':101232.00,'RPC0_bytes':106149445632},'rtt':rtts,'return_codes':{'head':0,'worker_expected_term':143},'cleanup':{'head_gpu_used_mib':[5,5],'worker_p100_used_mib':5},'raw_root':str(ev)}

pp=analyze('pp'); tg=analyze('tg')
assert pp['tokens']==[220] and tg['tokens']==expected_tg
# Final cleanup snapshots were created with live assertions after tg.
assert (root/'final-cleanup-a-second-box.txt').exists() and (root/'final-cleanup-worker-box.txt').exists()
sp_pp=18.190660317639722; sp_tg=4.782228346462811; t5a_pp=10.9973205; t5a_tg=2.8768436
comparisons={'speedwagon_T5B':{'pp_mean_tok_s':sp_pp,'tg_mean_tok_s':sp_tg,'stock_minus_speedwagon_percent':{'pp512':(pp['mean_tok_s']/sp_pp-1)*100,'tg32':(tg['mean_tok_s']/sp_tg-1)*100}},'stock_T5a_s':{'pp_mean_tok_s':t5a_pp,'tg_mean_tok_s':t5a_tg,'T5b_minus_T5a_percent':{'pp512':(pp['mean_tok_s']/t5a_pp-1)*100,'tg32':(tg['mean_tok_s']/t5a_tg-1)*100}}}
base={'schema':'t5b-s-final-summary-v1','status':'PASS','cell':'T5b-s','source_identity':{'commit':'152d337fadb93c2a099653c4072d5512c92c5bfd','server_sha256':'10d9f853283bd6aa4ec4ec4b1eed88ab74020baeda842cffcbdc880d4c38e200','worker_sha256':'adba4b54c5d0c5eade3ac37571761ae25ee34a113832c8b87d771dd54c46540e','model_parts':'7/7 SHA-256 PASS','model_total_bytes':model['total_bytes'],'source_set_sha256':model['source_set_sha256'],'content_id':model['content_id'],'origin':model['origin']},'placement':{'objective':{'abs_error_sum':plan['abs_error_sum'],'max_abs_error':plan['max_abs_error'],'ordered_abs_errors':plan['ordered_abs_errors']},'targets':plan['targets'],'achieved':plan['achieved'],'signed_delta':plan['signed_delta'],'owners':plan['owners'],'coverage':own['coverage'],'total_bytes':plan['total_bytes'],'contiguous_remainder':plan['contiguous_remainder'],'placement_sha256':hashlib.sha256((root/'placement.json').read_bytes()).hexdigest(),'ownership_sha256':hashlib.sha256((root/'tensor-ownership.json').read_bytes()).hexdigest()},'sessions':{'pp512':pp,'tg32':tg},'comparisons':comparisons,'acceptance':{'http_counts_tokens_timings':True,'within_group_full_token_stability':True,'cache_n_zero':True,'rpc_no_disk_cache':True,'head_and_worker_vmswap_zero':True,'worker_memory_swap_max_zero':True,'p100_unused':True,'network_errors_zero':True,'rtt_pre_post_both_sessions':True,'head_rc_zero_both':True,'worker_term_143_expected_both':True,'final_processes_ports_gpus_ram_clean':True},'limitations':['Stock/RPC assigns complete fused expert tensors by whole layer; Speedwagon assigns expert IDs within every layer.','Tier residuals are measured confounders: GPU0 and local RAM are over target, while GPU1 and remote RAM are under target; the directional effects are mixed and no throughput correction is applied.','Stock RPC/full-GGUF arithmetic and protocol differ from REOP/expert shards; results are preliminary topology characterization, not a high-bound or categorical substrate verdict.','RTT is informational and non-blocking on the dedicated-switch topology; all four requested receipts were nevertheless captured.'],'interpretation':{'primary_endpoint':'tg32','reason':'Stock remote whole layers execute every decoded token, while Speedwagon T5-B cold remote experts accounted for 276 of 115,200 warmup-plus-measured tg assignments (0.239583%).','pp512':'independently strong evidence; reported without substituting for decode'},'excluded_attempt':{'path':str(root/'pp-attempt1-rtt-shell'),'model_launch_reached':False,'timing_rows_used':0,'reason':'RTT helper shell declaration bug; preserved with cleanup proof'},'created_at_epoch':time.time()}
# Write tg checkpoint as a self-contained subset before the final summary.
tgc={'schema':'t5b-s-tg-checkpoint-v1','status':'PASS','source_parts_sha256':'7/7 PASS','placement':base['placement'],'session':tg,'comparisons':{'speedwagon_T5B_tg_mean_tok_s':sp_tg,'stock_vs_speedwagon_percent':comparisons['speedwagon_T5B']['stock_minus_speedwagon_percent']['tg32']},'acceptance':base['acceptance'],'limitations':base['limitations'],'created_at_epoch':time.time()}
tgp=root/'tg/checkpoint.json'; tgp.open('x').write(json.dumps(tgc,indent=2)+'\n'); tgsha=hashlib.sha256(tgp.read_bytes()).hexdigest(); (root/'tg/checkpoint.sha256').open('x').write(f'{tgsha}  {tgp}\n')
base['tg_checkpoint_sha256']=tgsha
fp=root/'final-summary.json'; fp.open('x').write(json.dumps(base,indent=2)+'\n'); fsha=hashlib.sha256(fp.read_bytes()).hexdigest(); (root/'final-summary.sha256').open('x').write(f'{fsha}  {fp}\n')
print(json.dumps({'status':'PASS','pp':{'mean':pp['mean_tok_s'],'sd':pp['sample_sd_tok_s'],'load_s':pp['load_elapsed_s'],'rtt':[pp['rtt']['pre-run']['mean_ms'],pp['rtt']['post-run']['mean_ms']],'vmstat':pp['vmstat_delta']},'tg':{'mean':tg['mean_tok_s'],'sd':tg['sample_sd_tok_s'],'rates':tg['measured_rates'],'load_s':tg['load_elapsed_s'],'rtt':[tg['rtt']['pre-run']['mean_ms'],tg['rtt']['post-run']['mean_ms']],'vmstat':tg['vmstat_delta'],'tokens':tg['tokens']},'comparisons':comparisons,'tg_checkpoint_sha256':tgsha,'final_summary_sha256':fsha},indent=2))
