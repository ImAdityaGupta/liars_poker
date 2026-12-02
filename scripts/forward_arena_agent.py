"""Forward only arena_key for one explicitly opened SSH session.

The key stays on the laptop. Replies implement the standard SSH-agent identity
and signing messages; no shell, filesystem or key export operations are exposed.
"""
import struct,threading
from pathlib import Path
import paramiko
class ArenaAgent:
    def __init__(self):self.key=paramiko.PKey.from_path(Path.home()/'.ssh/arena_key')
    def handle(self,channel):threading.Thread(target=self.serve,args=(channel,),daemon=True).start()
    @staticmethod
    def read(c,n):
        parts=[]
        while n:
            b=c.recv(n)
            if not b:raise EOFError()
            parts.append(b);n-=len(b)
        return b''.join(parts)
    def serve(self,c):
        try:
            while True:
                n=struct.unpack('>I',self.read(c,4))[0]
                if n>1024*1024:raise ValueError('Oversize agent request')
                q=paramiko.Message(self.read(c,n));kind=q.get_byte()[0];out=paramiko.Message()
                if kind==11:
                    out.add_byte(bytes([12]));out.add_int(1);out.add_string(self.key.asbytes());out.add_string('scoped archival session')
                elif kind==13:
                    blob=q.get_binary();data=q.get_binary();flags=q.get_int()
                    if blob!=self.key.asbytes():out.add_byte(bytes([5]))
                    else:
                        algorithm=('rsa-sha2-512' if flags&4 else 'rsa-sha2-256' if flags&2 else None) if self.key.get_name()=='ssh-rsa' else None
                        signature=self.key.sign_ssh_data(data,algorithm=algorithm)
                        out.add_byte(bytes([14]));out.add_string(signature.asbytes())
                else:out.add_byte(bytes([5]))
                raw=out.asbytes();c.sendall(struct.pack('>I',len(raw))+raw)
        except (EOFError,OSError):pass
        finally:c.close()
