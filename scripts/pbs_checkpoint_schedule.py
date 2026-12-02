"""Time-based full checkpoints with fail-closed, synchronous publication.

Default production use: first image at update 2, then every 3000 seconds.
The ten-minute margin accommodates a complete update and the measured write.
No training proceeds during publication; write errors propagate to the runner.
This bounds unsaved CFR work to the interval plus one indivisible update, not
an unconditional promise against arbitrarily stalled I/O or hardware failure.
"""
import time


class CheckpointSchedule:
    def __init__(self,checkpoint,*,seconds=3000,every=0,clock=time.monotonic):
        if seconds<0 or every<0 or not (seconds or every):raise ValueError('Invalid checkpoint schedule')
        self.checkpoint=checkpoint;self.seconds=seconds;self.every=every;self.clock=clock
        self.deadline=clock()+seconds if seconds else float('inf')
        self.last_iteration=None
        self.last_growth=None

    def restored(self,iteration,growth=None):
        self.last_iteration=iteration
        self.last_growth=growth
        self.deadline=self.clock()+self.seconds if self.seconds else float('inf')

    def due(self,iteration):
        if iteration<1 or iteration==self.last_iteration:return False
        return (self.last_iteration is None and iteration>=2 or
                bool(self.every and iteration%self.every==0) or self.clock()>=self.deadline)

    def save(self,stream,writer,*,force=False):
        if not force and not self.due(stream.iteration):return None
        if stream.iteration<1:return None
        growth=len(writer.manifest.get('growth',[])) if writer is not None else None
        if stream.iteration==self.last_iteration and growth==self.last_growth:return None
        # Start-to-start interval, so checkpoint I/O consumes part of the
        # interval rather than silently extending the recovery window.
        begun=self.clock()
        result=self.checkpoint.start(stream,writer,asynchronous=False)
        self.last_iteration=stream.iteration
        self.last_growth=growth
        self.deadline=begun+self.seconds if self.seconds else float('inf')
        return result
