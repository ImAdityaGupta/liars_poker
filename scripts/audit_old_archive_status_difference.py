"""Independently re-read the single changed historical status JSON. No deletion."""
import hashlib,json,shlex,time,faulthandler
from scripts.manage_old_research_transfer import BASE,REMOTE,DEST
from scripts.manage_six_g0 import rental,connect,command
from scripts.forward_arena_agent import ArenaAgent

NAME='artifacts/pbs_matrix_extension_20261116/gates.json'
META='artifacts/pbs55_20261105/reference74k_import/average_policy/metadata.json'

def main():
    faulthandler.dump_traceback_later(90)
    print('Connecting to active staging host',flush=True)
    with connect(rental(63415361)) as c,c.open_sftp() as s:
        print('Connected; reading manifests',flush=True)
        with s.open(REMOTE+'/transport.json') as f:transport=json.load(f)
        with s.open(REMOTE+'/archive_ready.json') as f:verification=json.load(f)
        assert verification['historical_hash_mismatches']==[NAME]
        with s.open(REMOTE+'/files/'+NAME,'rb') as f:original=f.read()
        entry={'bytes':len(original),'sha256':hashlib.sha256(original).hexdigest()}
        with s.open(REMOTE+'/status_audit_files.txt','w') as f:f.write(NAME+'\n'+META+'\n')
        command(c,'mkdir -p '+REMOTE+'/status_audit')
        ssh=shlex.join(['ssh','-p',str(transport['src_port']),'-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=20'])
        args=['rsync','-rlt','--checksum','--timeout=60','--files-from='+REMOTE+'/status_audit_files.txt','-e',ssh,
              'vastai_kaalia@'+transport['src_addr']+'::C.61054688/root/liars_poker/',REMOTE+'/status_audit/']
        agent=ArenaAgent();ch=c.get_transport().open_session();ch.request_forward_agent(agent.handle)
        print('Re-reading two small source records',flush=True)
        ch.exec_command(shlex.join(args))
        while not ch.exit_status_ready():
            if ch.recv_ready():ch.recv(65536)
            if ch.recv_stderr_ready():ch.recv_stderr(65536)
            time.sleep(.1)
        assert ch.recv_exit_status()==0,'Independent source re-read failed'
        print('Source re-read completed',flush=True)
        with s.open(REMOTE+'/status_audit/'+NAME,'rb') as f:data=f.read()
        assert len(data)==entry['bytes'] and hashlib.sha256(data).hexdigest()==entry['sha256']
        contents=json.loads(data);assert contents['passed'] and len(contents['checks'])==5
        receipt={'passed':True,'path':NAME,'sha256':entry['sha256'],'bytes':len(data),'source_instance':61054688,
                 'independent_source_read_matches':True,'contents':contents,'utc':time.time(),
                 'interpretation':'Mutable benchmark gate/status record differs from historical inventory. Current source independently reread and matches archived bytes; no policy tensor mismatch.'}
        (BASE/'old_status_difference_verified.json').write_text(json.dumps(receipt,indent=2))
        with s.open(REMOTE+'/status_audit/'+META,'rb') as f:metadata=f.read()
        assert len(metadata)==794 and hashlib.sha256(metadata).hexdigest()=='be64e51138888875143cba63695b1f84c242ce3bee1b79d4281479a3e7121081'
        folder=DEST/'supplement'/META;folder.parent.mkdir(parents=True,exist_ok=True);folder.write_bytes(metadata)
        with s.open(REMOTE+'/files/'+META,'wb') as f:f.write(metadata)
        supplemental={'passed':True,'files':[{'path':META,'bytes':794,'sha256':hashlib.sha256(metadata).hexdigest()}],
                      'restore':'Overlay supplement/ on extracted archive; this metadata completes H074.', 'utc':time.time()}
        (DEST/'supplement_verified.json').write_text(json.dumps(supplemental,indent=2))
        (BASE/'old_supplement_verified.json').write_text(json.dumps(supplemental,indent=2))
        faulthandler.cancel_dump_traceback_later()
        print(json.dumps(receipt))

if __name__=='__main__':main()
