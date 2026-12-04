"""Synthetic CPU fixture only: registered model ownership and exact review binding."""
import copy,json,sqlite3,unittest,tempfile,hashlib,types
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from songe.practice import frame,pool,prompts,store as practice
from songe.reading import rules
from songe import source_scope

HERE=Path(__file__).resolve().parent
MODEL='test/q38'
class Store:
    model_id=model_key=MODEL
    def __init__(self):
        self.db=sqlite3.connect(':memory:',check_same_thread=False)
        self.db.executescript('''CREATE TABLE models(id TEXT,config TEXT);
        CREATE TABLE versions(id TEXT,model_id TEXT,identifier TEXT);
        CREATE TABLE state(key TEXT,value TEXT);
        CREATE TABLE exchanges(id INTEGER,request TEXT,response TEXT,binding TEXT);
        CREATE TABLE signals(id TEXT,payload TEXT,model_id TEXT,retired_at REAL);
        CREATE TABLE practice(id TEXT,model_id TEXT,payload TEXT,kept INTEGER,created REAL DEFAULT 0,"drop" TEXT);''')
        self.state={'practice_requires_codex_review':True}
        for model in (MODEL,'test/other'):
            self.db.execute('INSERT INTO models VALUES (?,?)',(model,json.dumps({'public_model':model})))
            self.db.execute('INSERT INTO versions VALUES (?,?,?)',(model+':base',model,model))
    @contextmanager
    def connect(self):yield self.db
    def get(self,key,default=None):return self.state.get(key,default)
    def add(self,model=MODEL,index=1,hint=False):
        signal_id=next(f'{n:08x}' for n in range(index*100,index*100+100) if not pool.held_out(f'{n:08x}'))
        signal={'id':signal_id,'session':'session'+str(index),'source':'user','exchanges':{'1':index},'type':'correction','lesson':'Use fixture checks.'}
        response={'model':model,'choices':[{'message':{'role':'assistant','content':'Synthetic action.'}}]}
        self.db.execute('INSERT INTO exchanges VALUES (?,?,?,?)',(index,'{}',json.dumps(response),model+':base'))
        self.db.execute('INSERT INTO signals VALUES (?,?,?,NULL)',(signal_id,json.dumps(signal),MODEL))
        row=dict(id='scene'+str(index),signal_id=signal_id,signal={'session':signal['session']},messages=[{'role':'user','content':'Start'}],tools=[],teacher_note='Use fixture checks.',later=2,step_context=[{'role':'user','content':'Final decision'}])
        if hint:
            row['answer_hint']={'role':'assistant','content':'Synthetic answer'}
            row['answer_hint_reference']={'schema':1,'split':'train','model':MODEL,'practice_id':row['id'],'binding_sha256':practice.review_content_hash({'model':MODEL,'practice_id':row['id'],'messages':row['messages'],'tools':row['tools'],'answer_hint':row['answer_hint']})}
        row['codex_review']={'accepted':True,'content_sha256':practice.review_content_hash(row)}
        self.db.execute('INSERT INTO practice(id,model_id,payload,kept) VALUES (?,?,?,1)',(row['id'],MODEL,json.dumps(row)))
        return row

class ScopeContracts(unittest.TestCase):
    def test_provenance_only_terminal_tail_survives_owned_work_move_but_not_approval_withdrawal(self):
        store=Store();row=store.add(hint=True)
        with tempfile.TemporaryDirectory(dir=HERE) as root:
            night,config,work=self.legacy(store,row,root)
            snapshot=json.loads((work/'snapshot.json').read_text())
            metadata=source_scope.frozen_practice_metadata(night['record']['selected_revisions'],snapshot['pool'],legacy=True)
            self.assertNotIn('Synthetic answer',json.dumps(metadata));self.assertNotIn('Start',json.dumps(metadata))
            moved=work.with_name('retained-terminal');work.rename(moved);night.update(status='ready',phase='swap')
            self.assertFalse(source_scope.frozen_trained_eligible(night,store,config))
            self.assertTrue(source_scope.frozen_practice_eligible(store,config,metadata))
            row['codex_review']['accepted']=False
            store.db.execute('UPDATE practice SET payload=?',(json.dumps(row),))
            self.assertFalse(source_scope.frozen_practice_eligible(store,config,metadata))
    def test_modern_metadata_uses_native_final_context_and_cutoff_without_legacy_manual_gate(self):
        store=Store();row=store.add();self.unapprove(store,row);store.state['native_practice_review_after_rowid']=0
        config=types.SimpleNamespace(model_key=MODEL,learning='dreams')
        step=dict(id='practice:'+row['id']+'#s3',source_id=1,observed_id=0,context=row['step_context'],tools=row['tools'],hindsight=[{'role':'user','content':row['teacher_note']}])
        metadata=source_scope.frozen_practice_metadata({step['id']:1},[step])
        # The synthetic Store lacks the native lesson-admission tables; supply
        # only that fixture condition. Ownership, review and all scene/ID/hash
        # rules are actual code, and rejection is tested independently too.
        with patch.object(pool,'not_admitted',return_value=set()):
            self.assertTrue(source_scope.frozen_practice_eligible(store,config,metadata))
        with patch.object(pool,'not_admitted',return_value={row['signal_id']}):
            self.assertFalse(source_scope.frozen_practice_eligible(store,config,metadata))
        old=dict(step,id='practice:'+row['id'],context=row['messages'])
        old_meta=source_scope.frozen_practice_metadata({old['id']:1},[old])
        self.assertFalse(source_scope.frozen_practice_eligible(store,config,old_meta))
    def unapprove(self,store,row):
        row.pop('codex_review',None);store.db.execute('UPDATE practice SET payload=? WHERE id=?',(json.dumps(row),row['id']))
    def test_cutoff_accepts_new_native_kept_scene_but_keeps_old_pending_and_revisions_aligned(self):
        store=Store();old=store.add();new=store.add(index=2)
        self.unapprove(store,old);self.unapprove(store,new);store.state['native_practice_review_after_rowid']=1
        before=list(store.db.execute('SELECT id,payload FROM practice ORDER BY rowid'))
        with patch.object(pool,'not_admitted',return_value=set()):
            (step,)=pool.practice_steps(store)
            self.assertEqual(step['id'],'practice:'+new['id']+'#s3')
            self.assertEqual(pool.practice_revisions(store),{step['id']:step['source_id']})
        self.assertEqual([row['id'] for row in practice.practice(store,kept=True)],[new['id']])
        self.assertEqual(practice.counts(store)['pending_review'],1)
        self.assertEqual(practice.counts(store)['kept'],1)
        self.assertEqual(before,list(store.db.execute('SELECT id,payload FROM practice ORDER BY rowid')))
    def test_missing_or_invalid_cutoff_keeps_old_strict_review_policy(self):
        for cutoff in (None,-1,1.0,True,'1',{},[]):
            with self.subTest(cutoff=cutoff):
                store=Store();row=store.add();self.unapprove(store,row)
                if cutoff is not None:store.state['native_practice_review_after_rowid']=cutoff
                self.assertEqual(list(pool._kept_rows(store)),[])
        store.state['native_practice_review_after_rowid']=0
        self.assertEqual([row['id'] for _,row,_ in pool._kept_rows(store)],[row['id']])
    def test_new_native_kept_scene_still_requires_source_owner_and_native_admission(self):
        store=Store();own=store.add();foreign=store.add('test/other',2)
        self.unapprove(store,own);self.unapprove(store,foreign);store.state['native_practice_review_after_rowid']=0
        self.assertEqual([row['id'] for _,row,_ in pool._kept_rows(store)],[own['id']])
        with patch.object(pool,'not_admitted',return_value={own['signal_id']}):
            self.assertEqual(pool.practice_steps(store),[]);self.assertEqual(pool.practice_revisions(store),{})
    def test_new_hint_scene_still_requires_full_review_and_old_frozen_helper_ignores_cutoff(self):
        store=Store();row=store.add(hint=True);self.unapprove(store,row);store.state['native_practice_review_after_rowid']=0
        self.assertEqual(list(pool._kept_rows(store)),[])
        with tempfile.TemporaryDirectory(dir=HERE) as root:
            night,config,work=self.legacy(store,row,root)
            self.assertFalse(source_scope.frozen_trained_eligible(night,store,config))
    def legacy(self,store,row,root):
        store.root=Path(root);store.state['installation_id']='CPUFixtureOnly'
        # Native verify_work -> artifact_roots reads an initialized temporary
        # installation. Keep its ownership check real, too.
        from songe.log import Store as NativeStore
        native=NativeStore(store.root);native.set('installation_id','CPUFixtureOnly')
        work=store.root/'versions/night-12';work.mkdir(parents=True)
        (work/'songe_work.json').write_text(json.dumps({'night':12,'installation_id':'CPUFixtureOnly'}))
        (work/'trained.json').write_text('{"CPUFixtureOnly":true,"loss":1.0}')
        (work/'adapter').mkdir();(work/'adapter/CPUFixtureOnly.npz').write_bytes(b'fixture-only-not-real-weights')
        step=dict(id='practice:'+row['id'],source_id=1,observed_id=0,context=row['messages'],tools=row['tools'],hindsight=[{'role':'user','content':row['teacher_note']}])
        for name in ('answer_hint','answer_hint_reference'):
            if name in row:step[name]=row[name]
        (work/'snapshot.json').write_text(json.dumps({'pool':[step],'heldout':[]}))
        night=dict(id=12,model_id=MODEL,status='interrupted',phase='check',record={'work':str(work),'selected_revisions':{step['id']:1}})
        return night,types.SimpleNamespace(model_key=MODEL,learning='dreams'),work
    def test_trained_check_legacy_maps_exact_owned_row_without_relabeling_frozen_data(self):
        store=Store();row=store.add(hint=True)
        with tempfile.TemporaryDirectory(dir=HERE) as root:
            night,config,work=self.legacy(store,row,root)
            before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in work.rglob('*') if p.is_file()};record=copy.deepcopy(night)
            with patch.object(pool,'not_admitted',return_value=set()):self.assertEqual(pool.practice_steps(store)[0]['id'],'practice:'+row['id']+'#s3')
            self.assertTrue(source_scope.frozen_trained_eligible(night,store,config))
            self.assertTrue(source_scope.resume_allowed(night,store,config))
            self.assertEqual(night,record);self.assertEqual(before,{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in work.rglob('*') if p.is_file()})
    def test_legacy_never_authorizes_training_or_foreign_model_or_missing_trained_unit(self):
        store=Store();row=store.add()
        with tempfile.TemporaryDirectory(dir=HERE) as root:
            night,config,work=self.legacy(store,row,root)
            for change in ({'phase':'distill'},{'model_id':'test/other'},{'status':'accepted'}):
                with self.subTest(change=change):self.assertFalse(source_scope.frozen_trained_eligible(night|change,store,config))
            (work/'trained.json').unlink();self.assertFalse(source_scope.frozen_trained_eligible(night,store,config))
    def test_legacy_rejects_changed_revision_context_or_unapproved_payload(self):
        for change in ('revision','context','approval','deleted','notkept'):
            with self.subTest(change=change):
                store=Store();row=store.add()
                with tempfile.TemporaryDirectory(dir=HERE) as root:
                    night,config,work=self.legacy(store,row,root)
                    if change=='revision':night['record']['selected_revisions']['practice:'+row['id']]=2
                    elif change=='context':
                        path=work/'snapshot.json';data=json.loads(path.read_text());data['pool'][0]['context']=row['step_context'];path.write_text(json.dumps(data))
                    else:
                        if change=='approval':row['teacher_note']='changed without approval'
                        if change=='deleted':row['deleted']=True;row['codex_review']['content_sha256']=practice.review_content_hash(row)
                        store.db.execute('UPDATE practice SET payload=?,kept=?',(json.dumps(row),int(change!='notkept')))
                    self.assertFalse(source_scope.frozen_trained_eligible(night,store,config))
    def test_legacy_rejects_foreign_source_and_model_key_even_with_full_approval(self):
        for foreign in (False,True):
            with self.subTest(foreign_source=foreign):
                store=Store();row=store.add('test/other' if foreign else MODEL)
                with tempfile.TemporaryDirectory(dir=HERE) as root:
                    night,config,work=self.legacy(store,row,root)
                    if not foreign:config.model_key='test/other'
                    self.assertFalse(source_scope.frozen_trained_eligible(night,store,config))
    def test_actual_ownership_filters_foreign_training_source(self):
        store=Store();own=store.add();store.add('test/other',2)
        self.assertEqual([row['id'] for _,row,_ in pool._kept_rows(store)],[own['id']])
    def test_full_payload_change_revokes_approval(self):
        store=Store();row=store.add();row['teacher_note']='Different payload'
        store.db.execute('UPDATE practice SET payload=?',(json.dumps(row),))
        self.assertFalse(practice.codex_approved(row));self.assertEqual(list(pool._kept_rows(store)),[])
    def test_native_walk_final_id_context_and_revision_align(self):
        store=Store();row=store.add()
        with patch.object(pool,'not_admitted',return_value=set()):
            (step,)=pool.practice_steps(store)
            self.assertEqual(step['id'],'practice:'+row['id']+'#s3')
            self.assertEqual(step['context'],row['step_context'])
            self.assertEqual(pool.practice_revisions(store),{step['id']:step['source_id']})
    def test_bound_approved_hint_only_enters_train(self):
        store=Store();row=store.add(hint=True)
        with patch.object(pool,'not_admitted',return_value=set()):
            self.assertEqual(pool.practice_steps(store)[0]['answer_hint'],row['answer_hint'])
            store.state[pool.EXTRA_HELD_OUT_SCENES]=[row['id']]
            (held,)=pool.practice_steps(store,'held_out');self.assertNotIn('answer_hint',held);self.assertNotIn('answer_hint_reference',held)
    def test_invalid_hint_model_never_trains_even_if_full_payload_approved(self):
        store=Store();row=store.add(hint=True);row['answer_hint_reference']['model']='test/other'
        row['codex_review']['content_sha256']=practice.review_content_hash(row)
        store.db.execute('UPDATE practice SET payload=?',(json.dumps(row),));self.assertEqual(list(pool._kept_rows(store)),[])
    def test_tools_none_cache_uses_actual_schema(self):
        pool._TOOLS_DIGESTS.clear();a=[{'function':{'name':'first'}}];b=[{'function':{'name':'second'}}]
        self.assertNotEqual(pool.tools_digest(None,a),pool.tools_digest(None,b));self.assertEqual(pool.tools_digest(None,a),pool.digest(a))
    def test_typed_native_argument_stays_typed_but_wrong_string_payload_rejected(self):
        self.assertEqual(frame.coerce({'id':1},{'type':'object'}),{'id':1})
        with self.assertRaises(ValueError):frame.coerce(['bad'],{'type':'string'})
    def test_native_scene_schema_retains_other_tools_json(self):
        tools=[{'type':'function','function':{'name':'archive_mail','description':'Archive','parameters':{'type':'object','properties':{'id':{'type':'integer'}}}}}]
        schema=prompts.scene_schema(tools,tools)
        self.assertIn('json',prompts.ARG_FIELDS);self.assertIn('archive_mail',prompts.tools_section(tools,tools));self.assertIsInstance(schema,dict)
    def test_rule_harness_removed_and_native_whole_message_quotes_supported(self):
        self.assertEqual(rules.direct_rule_text('<system-reminder>noise</system-reminder>"Always use uv."'),'Always use uv.')

if __name__=='__main__':
    with (HERE/'scope-contracts.log').open('w') as log:result=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ScopeContracts))
    code=0 if result.wasSuccessful() else 1;receipt=dict(tests=result.testsRun,actual_exit_code=code,failures=len(result.failures),errors=len(result.errors),CPUFixtureOnly=True,productionWrites=False,GPU=False)
    (HERE/'scope-contracts-results.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt));raise SystemExit(code)
