"""Bound the owned JS request without altering the engine or its protocol."""
from copy import deepcopy
import json
import math
from pathlib import Path
import threading
import time
from stronghold_sim import RoomClient as OriginalRoomClient,WorkerError


class TimedRoomClient(OriginalRoomClient):
    """One sleeping watchdog per client; no per-action threads or timer objects.

    A timeout kills only this client's Node process. The actor receives the same
    WorkerError used for ordinary engine failures and discards the entire room.
    Requests are retained in RAM and written only on timeout for later replay.
    """
    def __init__(self,*,request_timeout=120.,timeout_log_dir=None,timeout_worker=None,**kwargs):
        if not math.isfinite(request_timeout) or request_timeout<=0:raise ValueError('request_timeout')
        self.request_timeout=float(request_timeout)
        self.timeout_log_dir=Path(timeout_log_dir) if timeout_log_dir else None
        self.timeout_worker=timeout_worker
        self._request_history=[];self._condition=threading.Condition()
        self._active_request=None;self._expired_request=None;self._watchdog_stopped=False
        self._watchdog=threading.Thread(target=self._watch_requests,name='owned-js-request-timeout',daemon=True)
        self._watchdog.start()
        try:super().__init__(**kwargs)
        except BaseException:
            self._stop_watchdog();raise

    def _watch_requests(self):
        with self._condition:
            while not self._watchdog_stopped:
                if self._active_request is None:
                    self._condition.wait();continue
                token,deadline=self._active_request
                remaining=deadline-time.monotonic()
                if remaining>0:
                    self._condition.wait(remaining);continue
                self._expired_request=token;self._active_request=None
                # Kill while holding the condition so a new request cannot race
                # this deadline. Killing unblocks the synchronous pipe read.
                if self.process.poll() is None:
                    try:self.process.kill()
                    except ProcessLookupError:pass

    def _timeout_error(self,msg):
        detail=dict(event='js_request_timeout',worker=self.timeout_worker,node_pid=self.process.pid,
            timeout_seconds=self.request_timeout,time=time.time(),request=deepcopy(dict(msg)),
            requests=self._request_history,stderr=self._stderr_summary())
        location=None
        if self.timeout_log_dir:
            self.timeout_log_dir.mkdir(parents=True,exist_ok=True)
            location=self.timeout_log_dir/f'timeout-worker-{self.timeout_worker}-node-{self.process.pid}-{time.time_ns()}.json'
            with location.open('x',encoding='utf-8') as f:json.dump(detail,f,ensure_ascii=False)
        return WorkerError(f'JS request timeout after {self.request_timeout:g}s: op={msg.get("op")}, '
            f'node_pid={self.process.pid}, diagnostic={location}')

    def reset(self,seed,mode_id,policy_version=0,compact=False,force_band=None):
        msg={'op':'reset','seed':int(seed),'modeId':mode_id,'policy_version':int(policy_version),'compact':bool(compact)}
        if force_band:msg['force_band']=str(force_band)
        return self.request(msg)

    def request(self,msg):
        if msg.get('op')=='reset':self._request_history=[]
        if self.timeout_log_dir:self._request_history.append(deepcopy(dict(msg)))
        token=object()
        with self._condition:
            if self._watchdog_stopped:raise WorkerError('Worker client is closed')
            if self._active_request is not None:raise RuntimeError('Concurrent client requests are unsupported')
            self._active_request=(token,time.monotonic()+self.request_timeout)
            self._expired_request=None;self._condition.notify()
        try:
            try:response=super().request(msg)
            except BaseException as error:
                with self._condition:expired=self._expired_request is token
                if expired:raise self._timeout_error(msg) from error
                raise
            with self._condition:expired=self._expired_request is token
            if expired:raise self._timeout_error(msg)
            return response
        finally:
            with self._condition:
                self._active_request=None;self._condition.notify()

    def _stop_watchdog(self):
        with self._condition:
            self._watchdog_stopped=True;self._condition.notify()
        self._watchdog.join(timeout=2)

    def close(self):
        self._stop_watchdog()
        if hasattr(self,'process'):
            try:super().close()
            finally:
                # The original client closes stdin only while the child is alive.
                # A deadline-killed child still leaves the Python pipe handle open.
                if self.process.stdin is not None and not self.process.stdin.closed:
                    self.process.stdin.close()
