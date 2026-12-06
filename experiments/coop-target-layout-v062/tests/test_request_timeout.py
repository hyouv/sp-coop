import json
from pathlib import Path
import sys,tempfile,time,unittest
from layout_rl.timed_client import TimedRoomClient
from stronghold_sim import WorkerError

WORKER='''import json,sys,time,os
for line in sys.stdin:
 q=json.loads(line)
 if q['op']=='close':break
 if q['op']=='hang':time.sleep(60)
 if q['op']=='error':print(json.dumps({'ok':False,'error':'ordinary engine failure'}),flush=True);continue
 print(json.dumps({'ok':True,'pid':os.getpid(),'op':q['op']}),flush=True)
'''

class RequestTimeoutChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)
        self.script=self.path/'fake_worker.py';self.script.write_text(WORKER)
        self.clients=[]
    def tearDown(self):
        for client in self.clients:
            client.close();self.assertFalse(client._watchdog.is_alive());self.assertIsNotNone(client.process.poll())
        self.temp.cleanup()
    def client(self):
        c=TimedRoomClient(node_bin=sys.executable,worker_script=self.script,verify_handshake=False,
            below_normal_priority=False,request_timeout=2,timeout_log_dir=self.path,timeout_worker=7)
        self.clients.append(c);c.request({'op':'hello'});c.request_timeout=.15
        return c
    def test_hung_request_kills_only_owned_process_and_records_full_room(self):
        healthy=self.client();hung=self.client()
        hung.request({'op':'reset','seed':123});hung.request({'op':'step','decision_id':0,'action_key':{'t':'ready'}})
        start=time.monotonic()
        with self.assertRaisesRegex(WorkerError,'JS request timeout'):hung.request({'op':'hang','decision_id':1})
        self.assertLess(time.monotonic()-start,3)
        hung.process.wait(timeout=2);self.assertIsNone(healthy.process.poll())
        self.assertEqual(healthy.request({'op':'step'})['op'],'step')
        files=list(self.path.glob('timeout-*.json'));self.assertEqual(len(files),1)
        record=json.loads(files[0].read_text());self.assertEqual(record['node_pid'],hung.process.pid)
        self.assertEqual([q['op'] for q in record['requests']],['reset','step','hang'])
        self.assertEqual(record['requests'][0]['seed'],123)
    def test_completed_request_deadline_does_not_kill_idle_or_next_room(self):
        c=self.client();watch=c._watchdog
        for i in range(20):self.assertEqual(c.request({'op':'step','decision_id':i})['op'],'step')
        time.sleep(.3);self.assertIsNone(c.process.poll())
        self.assertEqual(c.request({'op':'reset','seed':456})['op'],'reset')
        self.assertIs(c._watchdog,watch);self.assertEqual(len(c._request_history),1)
        self.assertFalse(list(self.path.glob('timeout-*.json')))
    def test_ordinary_engine_error_remains_recoverable(self):
        c=self.client()
        with self.assertRaisesRegex(WorkerError,'ordinary engine failure'):c.request({'op':'error'})
        self.assertIsNone(c.process.poll());self.assertFalse(list(self.path.glob('timeout-*.json')))

if __name__=='__main__':unittest.main()
