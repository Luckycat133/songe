"""Independent root memory/scheduler API tests. CPU fixtures only, no live state."""
import ast,asyncio,contextlib,hashlib,importlib.util,json,math,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from songe import memory,schedule
from songe.config import Config,training_fingerprint
from songe.platform import Memory
from songe.sleep import prepared_memory as prepared,stage_memory as stage

HERE=Path(__file__).resolve().parent
SRC=Path(schedule.__file__).parent
spec=importlib.util.spec_from_file_location('_scope_fixtures',HERE/'test_local_scope_contracts.py')
fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)
MEASURE={'peak_bytes':None,'device_peak_bytes':None,'error_bytes':0,'device_error_bytes':0,'projection':False,'stage':'trained_check_measurement'}
FULL={'peak_bytes':10_000,'device_peak_bytes':None,'error_bytes':500,'device_error_bytes':0,'margin_bytes':100,'stage':'full'}

@contextlib.contextmanager
def checkpoint():
    # Uses the already-tested synthetic actual Ownership + native work owner;
    # no source/approval predicate is patched.
    store=fixtures.Store();row=store.add(hint=True)
    with tempfile.TemporaryDirectory(dir=HERE) as root:
        night,_,work=fixtures.ScopeContracts().legacy(store,row,root)
        model=Path(root)/'synthetic-model';model.mkdir();(model/'config.json').write_text('{"model_type":"CPUFixtureOnly"}')
        config=Config(model=str(model),model_key=fixtures.MODEL,upstream='mlx',backend='mlx',learning='dreams',max_sequence=512,response_tokens=384,token_chunk=32,accumulation=4)
        store.state.update(current='fixture-base',candidate_generation=1,environment_fingerprint='fixture-env')
        store.state['calibration']={'model':config.model,'peak_correction':1.346,'memory_baseline':{'total':10_000_000_000},'rows':[{'host_peak_bytes':1_000_000_000,'device_peak_bytes':0,'phase_peaks':{'load':{'host_peak_bytes':500_000_000,'device_peak_bytes':0}}}]}
        store.rows=[night];store.nights=lambda:store.rows
        binding=prepared.identity(config,store,night)
        for name in ('configuration','expected','generation','environment','base_fingerprint'):night['record'][name]=binding[name]
        for name in ('anchors','gate-anchors','gate-drift'):(work/(name+'.json')).write_text('[]')
        (work/'training-policy.json').write_text('{}')
        sample=Memory(10_000_000_000,9_000_000_000)
        yield config,store,night,work,sample

def schedule_check_nodes():
    tree=ast.parse((SRC/'schedule.py').read_text());klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ModelScheduler')
    tick=next(n for n in klass.body if isinstance(n,ast.AsyncFunctionDef) and n.name=='tick')
    names={'check_model','checking_models'}
    nodes=[n for n in tick.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets)]
    assert len(nodes)==2
    fun=ast.AsyncFunctionDef(name='selected_check',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='self')],kwonlyargs=[],kw_defaults=[],defaults=[]),body=nodes+[ast.Return(ast.Name(id='checking_models',ctx=ast.Load()))],decorator_list=[])
    ns={'asyncio':asyncio,'check_resume':prepared.check_resume};exec(compile(ast.fix_missing_locations(ast.Module(body=[fun],type_ignores=[])),'actual-root-selected-check','exec'),ns)
    return ns['selected_check']

class GuardReview(unittest.TestCase):
    def test_valid_measurement_and_malformed_shapes_fail_closed(self):
        self.assertEqual(memory.current_prediction(FULL,lambda pid:dict(MEASURE),123)['projection'],False)
        for change in ({'peak_bytes':1},{'device_peak_bytes':1},{'error_bytes':1},{'device_error_bytes':1},{'projection':True},{'stage':'unknown'}):
            with self.subTest(change=change):self.assertEqual(memory.current_prediction(FULL,lambda pid:MEASURE|change,123),FULL)
    def test_regular_prediction_cannot_disable_allocation_projection(self):
        result=memory.current_prediction(FULL,lambda pid:FULL|{'projection':False},123)
        self.assertNotIn('projection',result)
    def test_source_missing_exception_or_invalid_reverts_to_fresh_full(self):
        self.assertEqual(memory.current_prediction(FULL,None,123),FULL)
        for value in (None,[],{},FULL|{'peak_bytes':math.nan},FULL|{'device_peak_bytes':1},FULL|{'error_bytes':0}):
            with self.subTest(value=value):self.assertEqual(memory.current_prediction(FULL,lambda pid:value,123),FULL)
        def failed(pid):raise ValueError('fixture revocation')
        self.assertEqual(memory.current_prediction(FULL,failed,123),FULL)
    def test_actual_check_sizing_requires_positive_fresh_load_admission(self):
        with checkpoint() as (config,store,night,work,sample):
            sizing=prepared.size(config,store,sample,{})
            self.assertTrue(prepared.measuring_check(sizing));self.assertGreater(prepared.required(sizing),0)
            self.assertGreater(sizing['host_bytes'],prepared.required(sizing));prepared.verify(config,store,sizing)
            # Zero/altered admission cannot be transported into the child.
            changed=dict(sizing);changed['prepared_startup']=dict(sizing['prepared_startup'],load_budget=dict(sizing['prepared_startup']['load_budget'],host_bytes=0,error_bytes=0))
            with self.assertRaises(ValueError):prepared.verify(config,store,changed)
    def test_actual_source_owner_phase_and_generation_revoke_measurement(self):
        import psutil
        with checkpoint() as (config,store,night,work,sample):
            sizing=prepared.size(config,store,sample,{})
            with patch.object(psutil,'Process',lambda pid:types.SimpleNamespace(create_time=lambda:1.0)):
                source=stage.Source(config,store,sizing);self.assertEqual(source(10),MEASURE)
                self.assertEqual(source(11),stage.original_prediction(sizing))
                night['phase']='rewind';self.assertEqual(source(10),stage.original_prediction(sizing))
                night['phase']='check';store.state['candidate_generation']=2;self.assertEqual(source(10),stage.original_prediction(sizing))
    def test_actual_source_input_mutation_reverts_to_full(self):
        import psutil
        with checkpoint() as (config,store,night,work,sample):
            sizing=prepared.size(config,store,sample,{})
            with patch.object(psutil,'Process',lambda pid:types.SimpleNamespace(create_time=lambda:1.0)):
                source=stage.Source(config,store,sizing);self.assertEqual(source(10),MEASURE)
                (work/'anchors.json').write_text('["changed fixture"]')
                self.assertEqual(source(10),stage.original_prediction(sizing))
    def test_source_review_withdrawal_does_not_leave_measurement_mode_running(self):
        import psutil
        from songe.source_scope import frozen_trained_eligible
        with checkpoint() as (config,store,night,work,sample):
            sizing=prepared.size(config,store,sample,{})
            with patch.object(psutil,'Process',lambda pid:types.SimpleNamespace(create_time=lambda:1.0)):
                source=stage.Source(config,store,sizing);night['status']='running'
                self.assertEqual(source(10),MEASURE)
                payload=json.loads(store.db.execute('SELECT payload FROM practice').fetchone()[0])
                payload['codex_review']['accepted']=False
                store.db.execute('UPDATE practice SET payload=?',(json.dumps(payload),))
                self.assertFalse(frozen_trained_eligible(night,store,config))
                self.assertEqual(source(10),stage.original_prediction(sizing))
    def test_scheduler_only_selected_eligible_model_can_freeze_reading(self):
        selected=schedule_check_nodes()
        fake=types.SimpleNamespace(choose_model=lambda:None)
        self.assertFalse(asyncio.run(selected(fake)))
        with checkpoint() as (config,store,night,work,sample):
            fake=types.SimpleNamespace(choose_model=lambda:fixtures.MODEL,config_for=lambda key:config,installation_store=types.SimpleNamespace(scoped=lambda key:store))
            self.assertTrue(asyncio.run(selected(fake)))
            night['phase']='distill';self.assertFalse(asyncio.run(selected(fake)))
    def test_scheduler_capture_baseline_uses_positive_required_api(self):
        tree=ast.parse((SRC/'schedule.py').read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='to_thread' and n.args and isinstance(n.args[0],ast.Name) and n.args[0].id=='capture_baseline']
        self.assertEqual(len(calls),1);kw=next(kw.value for kw in calls[0].keywords if kw.arg=='required_bytes')
        with checkpoint() as (config,store,night,work,sample):
            sizing=prepared.size(config,store,sample,{})
            actual=eval(compile(ast.Expression(kw),'actual-root-fresh-startup-requirement','eval'),{'startup_required':prepared.required,'sizing':sizing,'host':sizing['host_bytes']})
            self.assertEqual(actual,prepared.required(sizing));self.assertGreater(actual,0)
    def test_measurement_still_stops_on_real_critical_or_margin(self):
        for available,pressure,expected in ((9000,'critical','critical_pressure'),(50,'normal','memory_margin')):
            with self.subTest(expected=expected):
                callbacks=[];sample=Memory(10_000,available,pressure)
                class Platform:
                    name='CPUFixtureOnly'
                    def memory(self):return sample
                    def accelerators(self):return []
                ticks=iter(range(100));process=types.SimpleNamespace(returncode=None,pid=123)
                with patch.object(memory.time,'monotonic',lambda:next(ticks)),patch.object(memory,'process_tree_bytes',return_value=0):
                    result=memory.guard(process,Platform(),lambda m:callbacks.append(m),lambda m:callbacks.append(m),baseline=Memory(10_000,9000),margin_bytes=100,prediction_source=lambda pid:MEASURE)
                self.assertEqual(result.stop_reason['rule'],expected);self.assertTrue(callbacks)
        # After source withdrawal, native allocation-rate projection runs
        # again; an earlier measurement's projection=False must not stick.
        samples=[Memory(10_000,9000-500*i) for i in range(18)]
        class Falling:
            name='CPUFixtureOnly'
            index=0
            def memory(self):
                sample=samples[min(self.index,len(samples)-1)];self.index+=1;return sample
            def accelerators(self):return []
        callbacks=[];waits=[];calls=[];ticks=iter(range(100))
        class Stop:
            def is_set(self):return len(waits)>=20 or bool(callbacks)
            def wait(self,interval):waits.append(interval)
        def source(pid):calls.append(pid);return MEASURE if len(calls)<=2 else None
        with patch.object(memory.time,'monotonic',lambda:next(ticks)),patch.object(memory,'process_tree_bytes',return_value=None):
            memory.guard(types.SimpleNamespace(returncode=None,pid=123),Falling(),lambda sample:callbacks.append(sample),lambda sample:callbacks.append(sample),stop=Stop(),prediction_source=source)
        self.assertGreater(len(calls),2);self.assertEqual(callbacks[0].stop_reason['rule'],'allocation_rate')

if __name__=='__main__':
    with (HERE/'root-guard-review.log').open('w') as log:result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(GuardReview))
    code=0 if result.wasSuccessful() else 1
    receipt=dict(tests=result.testsRun,actual_exit_code=code,failures=len(result.failures),errors=len(result.errors),CPUFixtureOnly=True,productionWrites=False,GPU=False,sources={name:hashlib.sha256((SRC/name).read_bytes()).hexdigest() for name in ('schedule.py','memory.py','sleep/prepared_memory.py','sleep/stage_memory.py')})
    (HERE/'root-guard-results.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt));raise SystemExit(code)


async def test_native_tick_preserves_prepared_size_through_fresh_admission(config, store, monkeypatch):
    """A later sizing import must not replace the prepared continuation selector."""
    import asyncio
    import pytest
    from songe.artifacts import storage
    from songe.sleep import sizing, cleanup, calibration_state
    from tests.test_pressure_baseline import platform
    gb = 10**9
    config.calibration_available = True
    config.max_sequence = 64
    config.response_tokens = 1
    store.set('calibration', {'rows': [{'sequence': 64, 'host_peak_bytes': 50*gb, 'device_peak_bytes': 0, 'step_seconds': 1, 'response_tokens': 1, 'accumulation': 4}]})
    sample = memory.Snapshot(24*gb, 8*gb)
    machine = platform(sample)
    chosen = {'max_sequence': 64, 'response_tokens': 1, 'token_chunk': 1, 'accumulation': config.accumulation,
              'host_bytes': 50*gb, 'device_bytes': 0, 'margin_bytes': 2*gb,
              'prediction_error_bytes': 0, 'device_prediction_error_bytes': 0}
    calls = []
    monkeypatch.setattr(schedule, 'probe', lambda _: schedule.Probes(True, 1800, 0, 24, 8, True))
    monkeypatch.setattr(schedule, 'pending_export', lambda *args: None)
    monkeypatch.setattr(storage, 'admit_storage', lambda *args, **kwargs: None)
    monkeypatch.setattr(cleanup, 'collect_work', lambda *args: None)
    monkeypatch.setattr(sizing, 'choose_size', lambda *args: None)
    monkeypatch.setattr(prepared, 'check_resume', lambda *args, **kwargs: {'mode': 'trained_check_measurement'})
    monkeypatch.setattr(prepared, 'size', lambda *args, **kwargs: calls.append('prepared') or dict(chosen))
    monkeypatch.setattr(prepared, 'required', lambda size: 2*gb)
    monkeypatch.setattr(calibration_state, 'needs_growth', lambda *args: pytest.fail('check asked for training growth'))
    def admitted(*args, **kwargs):
        assert kwargs['required_bytes'] == 2*gb
        calls.append('fresh_admission')
        raise RuntimeError('fixture stops before any process launch')
    monkeypatch.setattr(schedule, 'capture_baseline', admitted)
    scheduler = schedule.Scheduler(config, store, None, machine)
    scheduler.last_traffic -= 2000
    monkeypatch.setattr(scheduler, 'enough', lambda: asyncio.sleep(0, result=True))
    with pytest.raises(RuntimeError, match='fixture stops before any process launch'):
        await scheduler.tick()
    assert calls == ['prepared', 'prepared', 'fresh_admission']
    assert scheduler.process is None
