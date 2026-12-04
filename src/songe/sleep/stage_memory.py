"""Stage-specific measured predictions; default is the original full envelope.

No model imports, tokenization, writes or global-drop ownership inference.
"""
import math
import os


def valid_bytes(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def geometry(sizing):
    return [sizing[k] for k in ('max_sequence', 'response_tokens', 'token_chunk', 'accumulation')]


def original_prediction(sizing):
    return {'peak_bytes': sizing['host_bytes'], 'device_peak_bytes': sizing['device_bytes'] or None,
            'error_bytes': sizing['prediction_error_bytes'],
            'device_error_bytes': sizing['device_prediction_error_bytes'],
            'stage': 'full'}


def metadata(pool, anchors, sizing, record, calibration, guard_pid, *, guard_birth=None):
    """Only actual final pool plus rehearsal, not selected-new-only revisions."""
    from ..steps import revision_id
    if not sizing or type(guard_pid) is not int or guard_pid <= 0 or not guard_birth:
        return None
    groups = []
    merged = {}
    for steps in (pool, anchors):
        group = {}
        for step in steps:
            key, revision = step.get('id'), revision_id(step)
            if not isinstance(key, str) or not key or type(revision) is not int or revision < 0:
                return None
            if key in merged and merged[key] != revision:
                return None
            group[key] = merged[key] = revision
        groups.append(group)
    if not groups[0]:
        return None
    return {'schema': 1, 'guard_pid': guard_pid, 'guard_birth': guard_birth, 'configuration': record.get('configuration'),
            'policy': (calibration.get('progress') or {}).get('policy'),
            'geometry': geometry(sizing), 'pool': groups[0], 'anchors': groups[1]}


def prediction(config, calibration, sizing, night, guard_pid, *, configuration, policy, guard_birth=None):
    try:
        return _prediction(config, calibration, sizing, night, guard_pid,
                           configuration=configuration, policy=policy, guard_birth=guard_birth)
    except Exception:
        return original_prediction(sizing)


def _prediction(config, calibration, sizing, night, guard_pid, *, configuration, policy, guard_birth=None):
    """A reduction is authorized only by complete, current measurement identity."""
    from .sizing import corrected, dimensions
    full = original_prediction(sizing)
    if not isinstance(night, dict) or night.get('status') != 'running':
        return full
    phase = night.get('phase')
    if phase not in {'distill', 'rewind'} or (phase == 'rewind' and config.learning != 'dreams'):
        return full
    record = night.get('record') or {}
    meta = record.get('memory_stage') or {}
    if (type(meta.get('schema')) is not int or meta.get('schema') != 1
            or type(guard_pid) is not int or guard_pid <= 0
            or type(meta.get('guard_pid')) is not int or meta.get('guard_pid') != guard_pid
            or not isinstance(configuration, str) or not configuration
            or not isinstance(policy, str) or not policy
            or not isinstance(guard_birth, str)
            or any(type(n) is not int or n <= 0 for n in geometry(sizing))
            or not isinstance(meta.get('geometry'), list)
            or any(type(n) is not int for n in meta.get('geometry', []))
            or not guard_birth or meta.get('guard_birth') != guard_birth
            or meta.get('configuration') != configuration or record.get('configuration') != configuration
            or not policy or meta.get('policy') != policy
            or (calibration.get('progress') or {}).get('policy') != policy
            or meta.get('geometry') != geometry(sizing)
            or calibration.get('model') != config.model):
        return full
    required = {}
    for name in ('pool', 'anchors'):
        group = meta.get(name)
        if not isinstance(group, dict) or (name == 'pool' and not group):
            return full
        for key, revision in group.items():
            if not isinstance(key, str) or not key or type(revision) is not int or revision < 0:
                return full
            if key in required and required[key] != revision:
                return full
            required[key] = revision
    # Keep every rehearsal identity. Missing calibration metadata cannot be
    # replaced by selected_revisions or by guessing prompt lengths.
    samples = calibration.get('samples') or []
    lengths = []
    for key, revision in required.items():
        matches = [s for s in samples if s.get('id') == key and s.get('revision') == revision]
        if any(type(s.get('revision')) is not int for s in matches):
            return full
        if len(matches) != 1:
            return full
        s = matches[0]
        teacher, student = s.get('teacher_sequence'), s.get('required_sequence')
        if (type(teacher) is not int or type(student) is not int
                or teacher < student or student <= 0):
            return full
        lengths.append(teacher)
    needed = max(lengths)
    # Standalone teacher rows do not measure a long teacher while accumulated
    # gradients and optimizer state are resident. They cannot complete a short
    # training row's coverage. Only a whole exact-geometry probe can authorize
    # a reduction: calibrate trains its same measured teacher for two updates
    # using the actual accumulation loop, and records the entire phase envelope.
    for key in ('peak_correction', 'device_peak_correction'):
        factor = calibration.get(key, 1.0)
        if not valid_bytes(factor) or factor < 1:
            return full
    raw_rows = calibration.get('rows', [])
    for name in ('rows', 'teacher_rows', 'capacity_limits', 'teacher_limits'):
        entries = calibration.get(name, [])
        if not isinstance(entries, list):
            return full
        for row in entries:
            if not isinstance(row, dict) or any(not valid_bytes(row.get(k))
                    for k in ('host_peak_bytes', 'device_peak_bytes')):
                return full
            if type(row.get('teacher_sequence')) is not int or row['teacher_sequence'] <= 0:
                return full
            peaks = row.get('phase_peaks', {})
            if not isinstance(peaks, dict) or any(not isinstance(p, dict)
                    or any(not valid_bytes(p.get(k)) for k in ('host_peak_bytes', 'device_peak_bytes'))
                    or any(not valid_bytes(p[k]) for k in ('extra_host_bytes', 'extra_device_bytes') if k in p)
                    for p in peaks.values()):
                return full
            if any(row[k] < p[k] for p in peaks.values()
                   for k in ('host_peak_bytes', 'device_peak_bytes')):
                return full
            if name == 'rows' and any(type(row.get(k)) is not int or row[k] <= 0
                    for k in ('sequence', 'response_tokens', 'token_chunk', 'accumulation')):
                return full
            if name == 'rows' and list(dimensions(row)) == geometry(sizing) and not {'load', 'teacher', 'train'} <= set(peaks):
                return full
    exact = [r for r in raw_rows if list(dimensions(r)) == geometry(sizing)]
    covered = [r for r in exact if r['teacher_sequence'] >= needed]
    if not covered or any(not {'load', 'teacher', 'train'} <= set(r.get('phase_peaks', {}))
                          for r in covered):
        return full
    try:
        # Coverage authorizes using measured geometry; it never erases a known
        # larger whole peak from another repeat with a shorter teacher.
        calibrated = corrected(calibration | {'rows': exact})
    except (ValueError, TypeError, OverflowError):
        return full
    whole = calibrated.get('rows', [])
    if any(not valid_bytes(r.get(k)) for r in whole
           for k in ('host_peak_bytes', 'device_peak_bytes')):
        return full
    host = max(r['host_peak_bytes'] for r in whole)
    device = max(r['device_peak_bytes'] for r in whole)
    nearest = min(r['teacher_sequence'] for r in covered)
    if host <= 0 or host > full['peak_bytes'] or device > (full['device_peak_bytes'] or 0):
        return full
    # Stage only host accounting. Dedicated-device prediction is kept at its
    # original full envelope throughout, so no new device credit is invented.
    return full | {'peak_bytes': host, 'stage': phase,
                   'teacher_required': needed, 'teacher_covered': nearest, 'night': night.get('id')}


class Source:
    """Read existing small Night metadata; no new Store or framework instance."""
    def __init__(self, config, store, sizing):
        from ..config import training_fingerprint
        from .calibration_state import policy_key
        self.config, self.store, self.sizing = config, store, sizing
        self.startup, self.owner = None, None
        try:
            from .prepared_memory import verify
            self.startup = verify(config, store, sizing, running=True)
        except Exception:
            pass
        try:
            self.configuration, self.policy = training_fingerprint(config), policy_key(config)
            self.calibration = store.get('calibration') or {}
        except Exception:
            self.configuration, self.policy, self.calibration = None, None, {}

    def __call__(self, pid):
        full = original_prediction(self.sizing)
        try:
            import psutil
            birth = str(psutil.Process(pid).create_time())
            if self.owner is None:
                self.owner = (pid, birth)
            if self.owner != (pid, birth):
                return full
            if self.startup:
                from .prepared_memory import unchanged
                if not unchanged(self.config, self.store, self.startup):
                    if self.startup.get('mode') == 'trained_check_measurement':
                        from .prepared_memory import check_cleanup_tail
                        if check_cleanup_tail(self.config,self.store,self.startup,pid,birth):
                            return dict(self.startup['prediction'])
                    return full
            if self.startup and self.startup.get('mode') == 'trained_check_measurement':
                return dict(self.startup['prediction'])
            nights = self.store.nights()
            result = prediction(self.config, self.calibration, self.sizing,
                              nights[-1] if nights else None, pid,
                              configuration=self.configuration, policy=self.policy, guard_birth=birth)
            if self.startup and result['stage'] == 'full':
                from .prepared_memory import unchanged
                n = nights[-1] if nights else {}
                meta = (n.get('record') or {}).get('memory_stage') or {}
                if (meta.get('guard_pid'), meta.get('guard_birth')) != (pid, birth) and unchanged(self.config, self.store, self.startup):
                    return self.startup['prediction'] | {'stage':'prepared_startup'}
            return result
        except Exception:
            return full


def full_phase_admission(config, store, platform, sizing, *, force_full=False):
    """Synchronous worker barrier before full-budget phases can allocate.

    Caller MUST publish a non-reduced Night phase before this call. No credit
    for global memory decline: only the exact current owned tree is consumed.
    """
    if not sizing:
        return None
    from ..memory import admit, process_tree_bytes
    leader = os.environ.get('SONGE_GUARD_PID', '')
    pid = int(leader) if leader.isdigit() and int(leader) == os.getppid() else os.getpid()
    owned = process_tree_bytes(platform, pid)
    host = sizing['host_bytes']
    if not force_full:
        from .prepared_memory import measuring_check, verify, required as startup_required
        if measuring_check(sizing):
            verify(config, store, sizing, running=True)
            # Already admitted a positive model-load budget. Credit only this
            # exact owned tree here; no claim about a whole check is made.
            host = startup_required(sizing)
    required = max(0, host - owned)
    # Device prediction never decreased: the parent guard has continuously
    # reserved its original remaining device need. Do not reserve it twice.
    return admit(platform, required, 0,
                 margin_bytes=sizing['margin_bytes'],
                 pressure_data=store.get('memory_pressure_history', {}))
