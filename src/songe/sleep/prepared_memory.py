"""Proof for a frozen, measured, owned prepared training continuation only."""
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def files(work, contents=None):
    result = {}
    for name in ('songe_work.json', 'snapshot.json', 'anchors.json'):
        path = work / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('prepared input is unavailable')
        data = path.read_bytes()
        if contents is not None:
            contents[name] = data
        result[name] = {'sha256': hashlib.sha256(data).hexdigest(),
                        'stat': [path.stat().st_dev, path.stat().st_ino, len(data), path.stat().st_mtime_ns]}
    if (work / 'trained.json').exists() or (work / 'trained.json').is_symlink():
        raise ValueError('training already completed')
    return result


def identity(config, store, night):
    from ..config import training_fingerprint
    from ..schedule import base_fingerprint
    from .calibration_state import policy_key
    r = night['record']
    return {'night': night['id'], 'work': r.get('work'),
            'configuration': training_fingerprint(config), 'policy': policy_key(config),
            'expected': store.get('current'), 'generation': store.get('candidate_generation'),
            'environment': store.get('environment_fingerprint'), 'base_fingerprint': base_fingerprint(config),
            'installation': store.get('installation_id'), 'selected_revisions':r.get('selected_revisions')}


def read(config, store):
    from .worker import verify_work, can_resume
    night = next((n for n in reversed(store.nights()) if can_resume(n, store, config)), None)
    if not night or night.get('phase') not in {'distill','rewind'} or not night['record'].get('selected_revisions'):
        return None
    work = Path(night['record']['work'])
    verify_work(work, store, night['id'])
    content = {}
    saved = files(work, content)
    snapshot = json.loads(content['snapshot.json'])
    anchors = json.loads(content['anchors.json'])
    return night, snapshot['pool'], anchors, identity(config, store, night), saved


def _step_teacher_upper_bound(step, sample_index, rev_id_fn):
    exact = sample_index.get((step.get('id'), rev_id_fn(step)))
    if exact is not None:
        return exact
    # Conservative upper bound (<= 2 chars/token + overhead) when a step's
    # revision changed (e.g. SFD teacher_note updated) since calibration.
    raw_chars = len(json.dumps(step, ensure_ascii=False))
    return max(1024, (raw_chars + 1) // 2)


def needed_teacher_sequence(config, store, calibration):
    """Max teacher_sequence actually needed by a resumable prepared Night, or None."""
    try:
        prepared = read(config, store)
    except Exception:
        return None
    if not prepared:
        return None
    _, pool, anchors, _, _ = prepared
    from ..steps import revision_id as _rev_id

    sample_index = {
        (s.get('id'), s.get('revision')): s.get('teacher_sequence')
        for s in ((calibration or {}).get('samples') or [])
        if isinstance(s.get('teacher_sequence'), int) and s.get('teacher_sequence') > 0
    }
    lengths = [
        _step_teacher_upper_bound(step, sample_index, _rev_id)
        for step in (*pool, *anchors)
    ]
    return max(lengths) if lengths else None


def size(config, store, sample, history, normal=None):
    """Use the real sample; enumerate exact rows without a fictitious free RAM."""
    checked = check_size(config, store, sample, history, normal)
    if measuring_check(checked):
        return checked
    from .stage_memory import metadata, prediction, valid_bytes
    from .sizing import corrected, dimensions, PressureHistory, spread
    try:
        prepared = read(config, store)
        if not prepared or sample.pressure == 'critical':
            return normal
        night, pool, anchors, binding, saved = prepared
        calibration = store.get('calibration') or {}
        if any(not valid_bytes(r.get(k)) for r in calibration.get('rows', []) for k in ('host_peak_bytes','device_peak_bytes')):
            return normal
        if any(not valid_bytes(r.get(k)) for r in calibration.get('teacher_rows', []) for k in ('host_peak_bytes','device_peak_bytes')):
            return normal
        if any(not valid_bytes(r.get(k)) for r in calibration.get('capacity_limits', []) for k in ('host_peak_bytes','device_peak_bytes')):
            return normal
        if any(not isinstance(p, dict) or any(not valid_bytes(p.get(k)) for k in ('host_peak_bytes','device_peak_bytes'))
               for r in calibration.get('rows', []) for ph,p in r.get('phase_peaks', {}).items() if ph in {'teacher','summary'}):
            return normal
        cal = corrected(calibration)
        rows = cal.get('rows', [])
        margin = PressureHistory(history).margin_for(sample)
        boundary = min((r['sequence'] for r in cal.get('capacity_limits', [])
                        if dimensions(r)[1] <= config.response_tokens and dimensions(r)[2] == 1), default=None)
        floor = {k: max((p.get(k, 0) for r in rows for ph,p in r.get('phase_peaks', {}).items()
                        if ph in {'teacher','summary'}), default=0)
                 for k in ('host_peak_bytes','device_peak_bytes')}
        minimum_sequence = max(min(r['sequence'] for r in rows),
                               min(r['sequence']-dimensions(r)[1] for r in rows)+config.response_tokens)
        # Bound teacher rows to what this frozen Night actually needs when all
        # pool + anchor lengths are recorded in calibration.samples.
        from ..steps import revision_id as _rev_id
        sample_index = {
            (s.get('id'), s.get('revision')): s.get('teacher_sequence')
            for s in (calibration.get('samples') or [])
            if isinstance(s.get('teacher_sequence'), int) and s.get('teacher_sequence') > 0
        }
        needed_lengths = [
            _step_teacher_upper_bound(step, sample_index, _rev_id)
            for step in (*pool, *anchors)
        ]
        needed_teacher = max(needed_lengths) if needed_lengths else None
        valid_teachers = [
            r for r in cal.get('teacher_rows', [])
            if valid_bytes(r.get('host_peak_bytes')) and valid_bytes(r.get('device_peak_bytes'))
        ]
        if needed_teacher is not None:
            covering = [
                r['teacher_sequence']
                for r in valid_teachers
                if r.get('teacher_sequence', 0) >= needed_teacher
            ]
            if covering:
                cap = min(covering)
                valid_teachers = [
                    r for r in valid_teachers if r.get('teacher_sequence', 0) <= cap
                ]
        options = []
        for row in rows:
            seq, response, chunk, accum = dimensions(row)
            if (accum != config.accumulation or response != config.response_tokens
                    or seq < minimum_sequence or seq > config.max_sequence or chunk > min(config.token_chunk, response)
                    or min(seq-response, response, chunk) <= 0
                    or boundary is not None and seq >= boundary):
                continue
            same = [r for r in rows + cal.get('capacity_limits', []) if dimensions(r)[:3] == (seq,response,chunk)]
            if any(not valid_bytes(r.get(k)) for r in same for k in floor):
                continue
            teachers = valid_teachers
            peaks = {k:max([floor[k]]+[r[k] for r in same]+[r.get(k,0) for r in teachers]) for k in floor}
            sizing = {'max_sequence':seq,'response_tokens':response,'token_chunk':chunk,'accumulation':accum,
                      'host_bytes':peaks['host_peak_bytes'],'device_bytes':peaks['device_peak_bytes'],
                      'margin_bytes':margin, 'prediction_error_bytes':max(peaks['host_peak_bytes']//20,spread(same,'host_peak_bytes')),
                      'device_prediction_error_bytes':max(peaks['device_peak_bytes']//20,spread(same,'device_peak_bytes')),
                      'max_teacher_sequence':max([r.get('teacher_sequence',0) for r in rows]+[r['teacher_sequence'] for r in teachers]),
                      'cost_model':None, 'memory':__import__('dataclasses').asdict(sample)}
            # Reuse the existing complete pool/rehearsal coverage proof, including load.
            meta = metadata(pool, anchors, sizing, night['record'], calibration, 1, guard_birth='prepared')
            fake = dict(night, status='running', phase='rewind', record=night['record']|{'memory_stage':meta})
            stage = prediction(config, calibration, sizing, fake, 1, configuration=binding['configuration'],
                               policy=binding['policy'], guard_birth='prepared')
            if (stage.get('stage') != 'rewind' or stage['peak_bytes'] + sizing['prediction_error_bytes'] + margin > sample.available
                    or (sizing['device_bytes'] and not sample.vram)
                    or any(sizing['device_bytes'] > a.memory_free for a in sample.vram)):
                continue
            proof = {'schema':1, 'full_budget':{k:v for k,v in sizing.items() if k not in ('memory','cost_model')}, 'binding':binding, 'files':saved, 'calibration':digest(calibration),
                     'geometry':[seq,response,chunk,accum], 'prediction':stage}
            sizing['prepared_startup'] = proof
            options.append(sizing)
        if not options:
            return normal
        best = max(options, key=lambda s:(s['max_sequence'],s['token_chunk']))
        if normal and (normal['max_sequence'],normal['token_chunk']) > (best['max_sequence'],best['token_chunk']):
            return normal
        return best
    except Exception:
        return normal


def verify(config, store, sizing, *, running=False, include_inputs=False):
    """Child pre-load proof recheck. No proof is a normal full-budget path."""
    proof = (sizing or {}).get('prepared_startup')
    if not proof:
        return None
    if measuring_check(sizing):
        return _verify_check(config, store, sizing, running=running, include_inputs=include_inputs)
    from .worker import verify_work
    from .stage_memory import geometry
    nights = store.nights()
    night = next((n for n in nights if n['id'] == proof['binding']['night']), None)
    if not night or night['status'] not in ({'interrupted','running'} if running else {'interrupted'}):
        raise ValueError('prepared continuation no longer available')
    work = Path(proof['binding']['work'])
    verify_work(work, store, night['id'])
    contents = {}
    saved = files(work, contents)
    if (proof.get('schema') != 1 or {k:v for k,v in sizing.items() if k not in ('memory','cost_model','prepared_startup')} != proof.get('full_budget')
            or identity(config,store,night) != proof['binding'] or geometry(sizing) != proof['geometry']
            or saved != proof['files'] or digest(store.get('calibration') or {}) != proof['calibration']):
        raise ValueError('prepared continuation identity changed')
    r = night['record']
    if any(r.get(k) != proof['binding'][k] for k in ('expected','generation','configuration','environment','base_fingerprint')):
        raise ValueError('prepared Night identity changed')
    inputs = {'snapshot':json.loads(contents['snapshot.json']), 'anchors':json.loads(contents['anchors.json'])}
    # Reproduce the plan from the exact bytes just checked; the sentinel owner
    # is solely a pure calculation input, never a runtime PID authorization.
    from .stage_memory import metadata, prediction
    calibration = store.get('calibration') or {}
    meta = metadata(inputs['snapshot']['pool'], inputs['anchors'], sizing,
                    r, calibration, 1, guard_birth='prepared')
    planned_night = dict(night, status='running', phase='rewind', record=r|{'memory_stage':meta})
    calculated = prediction(config, calibration, sizing, planned_night, 1,
                            configuration=proof['binding']['configuration'],
                            policy=proof['binding']['policy'], guard_birth='prepared')
    if calculated != proof['prediction'] or calculated.get('stage') != 'rewind':
        raise ValueError('prepared measured budget changed')
    if include_inputs:
        return proof | {'inputs': inputs}
    return proof


def required(sizing):
    proof = (sizing or {}).get('prepared_startup')
    if measuring_check(sizing):
        return proof['load_budget']['host_bytes'] + proof['load_budget']['error_bytes']
    return proof['prediction']['peak_bytes'] + sizing['prediction_error_bytes'] if proof else sizing['host_bytes']


def unchanged(config, store, proof):
    """Per-sample small identity/stat check; never re-read/tokenize the snapshot."""
    if proof.get('mode') == 'trained_check_measurement':
        return _unchanged_check(config, store, proof)
    try:
        night = next(n for n in store.nights() if n['id'] == proof['binding']['night'])
        if night['status'] not in {'interrupted','running'} or night.get('phase') not in {'distill','rewind','select'}:
            return False
        if (proof.get('schema') != 1 or identity(config,store,night) != proof['binding']
                or digest(store.get('calibration') or {}) != proof['calibration']):
            return False
        if any(night['record'].get(k) != proof['binding'][k] for k in ('expected','generation','configuration','environment','base_fingerprint')):
            return False
        work=Path(proof['binding']['work'])
        if (work/'trained.json').exists() or (work/'trained.json').is_symlink():
            return False
        for name, entry in proof['files'].items():
            p=work/name
            if p.is_symlink():
                return False
            st=p.stat()
            if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns] != entry['stat']:
                return False
        return True
    except Exception:
        return False


def measuring_check(sizing):
    """This is an actual already-trained check measurement, not a forecast."""
    return ((sizing or {}).get('prepared_startup') or {}).get('mode') == 'trained_check_measurement'


def _latest(config, store, running=False):
    from .worker import can_resume
    for night in reversed(store.nights()):
        if night.get('status') == 'running':
            return night if running else None
        if can_resume(night, store, config):
            return night
    return None


def _check_files(work, contents=None):
    from .worker import files_fingerprint
    result = {}
    for name in ('songe_work.json', 'snapshot.json', 'anchors.json', 'gate-anchors.json',
                 'gate-drift.json', 'training-policy.json', 'trained.json'):
        path = work/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('frozen trained input is unavailable')
        raw = path.read_bytes()
        if contents is not None:
            contents[name] = raw
        st = path.stat()
        result[name] = {'sha256': hashlib.sha256(raw).hexdigest(),
                        'stat': [st.st_dev, st.st_ino, len(raw), st.st_mtime_ns]}
    adapter = work/'adapter'
    if adapter.is_symlink() or not adapter.is_dir():
        raise ValueError('trained adapter is unavailable')
    entries = {}
    for path in sorted(adapter.rglob('*')):
        if path.is_symlink():
            raise ValueError('linked trained adapter')
        if path.is_file():
            st = path.stat()
            entries[str(path.relative_to(work))] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]
    if not any(n.endswith(('.safetensors','.bin','.pt','.npz')) and row[2] > 0 for n,row in entries.items()):
        raise ValueError('actual trained weights required')
    return result, {'path': str(adapter), 'fingerprint': files_fingerprint(adapter), 'files': entries}


def check_resume(config, store, *, running=False):
    """Native latest trained/check continuation; grants no whole-memory credit."""
    try:
        from ..source_scope import resume_allowed
        from .worker import verify_work
        # The cooperative measurement initially targets native MLX adapters;
        # fused/export resources keep their existing separately measured path.
        from .fusion_profile import profile
        if config.upstream != 'mlx' or config.artifact_kind not in (None, '', 'mlx-adapter') or profile(config) is not None:
            return None
        night = _latest(config, store, running)
        if not night or night.get('phase') != 'check' or not resume_allowed(night, store, config):
            return None
        if (night['record'].get('check_memory_full_required')
                or night['status'] not in ({'interrupted','running'} if running else {'interrupted'})):
            return None
        work = Path(night['record']['work'])
        verify_work(work, store, night['id'])
        saved, adapter = _check_files(work)
        trained = json.loads((work/'trained.json').read_bytes())
        if not isinstance(trained, dict) or not trained:
            return None
        binding = identity(config, store, night)
        if any(night['record'].get(k) != binding[k] for k in ('expected','generation','configuration','environment','base_fingerprint')):
            return None
        from ..source_scope import frozen_practice_metadata, frozen_practice_eligible
        snapshot = json.loads((work/'snapshot.json').read_bytes())
        source = frozen_practice_metadata(binding['selected_revisions'], snapshot['pool'])
        if not frozen_practice_eligible(store, config, source):
            return None
        return {'mode': 'trained_check_measurement', 'binding': binding, 'files': saved,
                'adapter': adapter, 'source_metadata': source,
                'calibration': digest(store.get('calibration') or {})}
    except (OSError, ValueError, TypeError, KeyError, StopIteration):
        return None


def check_size(config, store, sample, history, normal=None):
    """Positive measured load admission; check itself uses native measurement guard.

    The load observation is not a claim that it covers any check forward. The
    original whole envelope remains in sizing for every invalidation/fallback.
    """
    from .sizing import corrected, PressureHistory, spread
    from .stage_memory import valid_bytes
    try:
        proof = check_resume(config, store)
        if not proof or sample.pressure == 'critical':
            return normal
        saved = store.get('calibration') or {}
        if saved.get('model') != config.model or saved.get('memory_baseline', {}).get('total') != sample.total:
            return normal
        measured = corrected(saved)
        rows = measured.get('rows', [])
        loads = [r['phase_peaks']['load'] for r in rows if 'load' in r.get('phase_peaks', {})]
        if not loads or any(not valid_bytes(p.get(k)) for p in loads for k in ('host_peak_bytes','device_peak_bytes')):
            return normal
        load_host = int(max(p['host_peak_bytes'] for p in loads))
        load_device = int(max(p['device_peak_bytes'] for p in loads))
        if load_host <= 0:
            return normal
        load_error = max(load_host//20, spread(loads, 'host_peak_bytes'))
        device_error = max(load_device//20, spread(loads, 'device_peak_bytes'))
        margin = PressureHistory(history).margin_for(sample)
        if load_host+load_error+margin > sample.available:
            return normal
        if load_device and (not sample.vram or any(load_device+device_error > d.memory_free for d in sample.vram)):
            return normal
        whole = rows + measured.get('teacher_rows', []) + measured.get('capacity_limits', []) + measured.get('teacher_limits', [])
        if not whole or any(not valid_bytes(r.get(k)) for r in whole for k in ('host_peak_bytes','device_peak_bytes')):
            return normal
        host = int(max(r['host_peak_bytes'] for r in whole))
        device = int(max(r['device_peak_bytes'] for r in whole))
        sizing = {k:getattr(config,k) for k in ('max_sequence','response_tokens','token_chunk','accumulation')}
        sizing |= {'host_bytes':host,'device_bytes':device,'margin_bytes':margin,
                   'prediction_error_bytes':max(host//20, (normal or {}).get('prediction_error_bytes',0)),
                   'device_prediction_error_bytes':max(device//20, (normal or {}).get('device_prediction_error_bytes',0)),
                   'cost_model':None,'memory':__import__('dataclasses').asdict(sample)}
        # No training sample or teacher-length admission is performed here.
        proof |= {'schema':1,'geometry':[sizing[k] for k in ('max_sequence','response_tokens','token_chunk','accumulation')],
                  'full_budget':{k:v for k,v in sizing.items() if k not in ('memory','cost_model')},
                  'load_budget':{'host_bytes':load_host,'device_bytes':load_device,'error_bytes':load_error,'device_error_bytes':device_error},
                  'prediction':{'peak_bytes':None,'device_peak_bytes':None,'error_bytes':0,'device_error_bytes':0,
                                'projection':False,'stage':'trained_check_measurement'},
                  'meaning':'Positive known model-load admission; actual whole check is measured, not predicted.'}
        sizing['prepared_startup'] = proof
        return sizing
    except (OSError, ValueError, TypeError, KeyError, StopIteration):
        return normal


def _verify_check(config, store, sizing, *, running=False, include_inputs=False):
    proof = sizing['prepared_startup']
    actual = check_resume(config, store, running=running)
    if actual is None or actual != {k:v for k,v in proof.items() if k in ('mode','binding','files','adapter','source_metadata','calibration')}:
        raise ValueError('trained check continuation identity changed')
    if {k:v for k,v in sizing.items() if k not in ('memory','cost_model','prepared_startup')} != proof.get('full_budget'):
        raise ValueError('trained check startup budget changed')
    if proof.get('prediction') != {'peak_bytes':None,'device_peak_bytes':None,'error_bytes':0,'device_error_bytes':0,'projection':False,'stage':'trained_check_measurement'}:
        raise ValueError('invalid native check measurement policy')
    from .sizing import corrected, spread
    rows=corrected(store.get('calibration') or {}).get('rows', [])
    loads=[r['phase_peaks']['load'] for r in rows if 'load' in r.get('phase_peaks', {})]
    if not loads:
        raise ValueError('measured model load required')
    host=int(max(p['host_peak_bytes'] for p in loads))
    device=int(max(p['device_peak_bytes'] for p in loads))
    expected={'host_bytes':host,'device_bytes':device,'error_bytes':max(host//20,spread(loads,'host_peak_bytes')),
              'device_error_bytes':max(device//20,spread(loads,'device_peak_bytes'))}
    if host <= 0 or proof.get('load_budget') != expected or required(sizing) <= 0:
        raise ValueError('positive unchanged model load budget required')
    if include_inputs:
        work=Path(proof['binding']['work'])
        return proof | {'inputs': {'snapshot':json.loads((work/'snapshot.json').read_bytes()),
                                   'anchors':json.loads((work/'anchors.json').read_bytes())}}
    return proof


def _unchanged_check(config, store, proof, *, allow_full=False):
    try:
        night = _latest(config, store, running=True)
        if not night or night['id'] != proof['binding']['night'] or night.get('phase') != 'check':
            return False
        from ..source_scope import frozen_practice_eligible
        if not frozen_practice_eligible(store, config, proof['source_metadata']):
            return False
        if (night['record'].get('check_memory_full_required') and not allow_full) or identity(config,store,night) != proof['binding']:
            return False
        if any(night['record'].get(k) != proof['binding'][k] for k in ('expected','generation','configuration','environment','base_fingerprint')):
            return False
        if digest(store.get('calibration') or {}) != proof['calibration']:
            return False
        work=Path(proof['binding']['work'])
        for name, entry in proof['files'].items():
            p=work/name
            if p.is_symlink():return False
            st=p.stat()
            if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns] != entry['stat']:return False
        for name, entry in proof['adapter']['files'].items():
            p=work/name
            if p.is_symlink():return False
            st=p.stat()
            if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns] != entry:return False
        from .worker import files_fingerprint
        return files_fingerprint(work/'adapter') == proof['adapter']['fingerprint']
    except (OSError, ValueError, TypeError, KeyError, StopIteration):
        return False


def check_provenance(config, store, proof):
    """The frozen source fence still applies after reverting memory to full."""
    return _unchanged_check(config, store, proof, allow_full=True)


def finalizing_check(proof, pid, birth):
    """Owner-bound resource cleanup marker; never a gate/training grant."""
    return {'identity':digest({k:v for k,v in proof.items() if k != 'inputs'}),
            'guard_pid':pid,'guard_birth':str(birth),'check_finished':True,
            'meaning':'Completed native check; this owned process is only finalizing.'}


def check_cleanup_tail(config, store, proof, pid, birth):
    """Keep actual-pressure guard through terminal filesystem cleanup only."""
    try:
        if type(pid) is not int or pid <= 0 or not birth:
            return False
        night=next(n for n in store.nights() if n['id']==proof['binding']['night'])
        if night.get('status') not in {'ready','rejected'}:
            return False
        if night['record'].get('check_measurement_finalizing') != finalizing_check(proof,pid,birth):
            return False
        if identity(config,store,night)!=proof['binding'] or digest(store.get('calibration') or {})!=proof['calibration']:
            return False
        if any(night['record'].get(k)!=proof['binding'][k] for k in ('expected','generation','configuration','environment','base_fingerprint')):
            return False
        from ..source_scope import frozen_practice_eligible
        return frozen_practice_eligible(store,config,proof['source_metadata'])
    except (OSError,ValueError,TypeError,KeyError,StopIteration):
        return False
