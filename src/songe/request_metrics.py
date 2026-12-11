"""Body-free ASGI request telemetry. Importing this module loads no model.

Mount around either Songe proxy (full user latency) or native bridge (excludes
Songe wake/load/routing). Requests/responses pass unchanged. Only numeric metrics
and approved public identities/enums are persisted; bodies exist transiently for
bounded JSON/SSE decoding and are never logged.
"""
import asyncio
import hashlib
import json
import math
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

VERSION = 'songe-observed-v1'
MAX_CAPTURE = 1024 * 1024
MAX_REQUEST_CAPTURE = 64 * 1024 * 1024
FINISH = {'stop', 'length', 'tool_calls', 'function_call', 'content_filter'}
NUMERIC_SETTINGS = ('temperature', 'top_p', 'top_k', 'min_p', 'max_tokens',
                    'max_completion_tokens', 'max_output_tokens', 'repetition_penalty', 'seed')
TIMINGS = ('prompt_n', 'cache_n', 'predicted_n', 'prompt_ms', 'predicted_ms',
           'prompt_per_second', 'predicted_per_second', 'peak_memory',
           'draft_rounds', 'draft_n', 'draft_n_accepted')


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def public_name(value, model_map=None):
    if not isinstance(value, str):
        return None
    value = (model_map or {}).get(value, value)
    # Absolute native weight paths never become model names in the journal.
    if value.startswith('/') or not re.fullmatch(r'[A-Za-z0-9._+:/-]{1,160}', value):
        return None
    return value


def base_row(source='bridge', configuration=None):
    return {'schema': 1, 'derivation': VERSION, 'workload': 'agent_observed',
            'request_id': uuid.uuid4().hex, 'model': None,
            'observed_at': datetime.now(timezone.utc).isoformat(),
            'source': source, 'status': 'incomplete', 'http_status': None,
            'prompt_tokens': None, 'output_tokens': None, 'cached_tokens': None,
            'uncached_prompt_tokens': None, 'prefix_cache_state': 'unknown',
            'cold_load': None, 'server_ttft_seconds': None, 'request_seconds': None,
            'prefill_seconds': None, 'decode_seconds': None,
            'prefill_tok_s': None, 'decode_tok_s': None,
            'native_reported_prompt_seconds': None, 'native_reported_decode_seconds': None,
            'native_duration_source': 'runtime_rate_derived_not_independent_duration',
            'finish_reason': None, 'speed_eligible': False, 'quality_verified': False,
            'reasoning_tokens': None, 'text_output_tokens': None,
            'power_watts': None, 'configuration': configuration or {},
            'ttft_scope': 'bridge_receipt_to_first_visible_output' if source == 'bridge' else 'songe_receipt_to_first_visible_output',
            'total_scope': 'bridge_receipt_to_final_body_excludes_songe_cold_load' if source == 'bridge' else 'songe_receipt_to_final_body',
            'availability': {'exact_prefill_seconds': 'not_exposed', 'exact_decode_seconds': 'not_exposed',
                             'cold_load': 'not_observed', 'quality': 'not_independently_scored',
                             'power': 'not_sampled', 'tokens': 'usage_not_observed'}}


def apply_payload(row, payload, model_map=None):
    if not isinstance(payload, dict):
        return False
    event = payload.get('type')
    visible_response_delta = (event in {'response.output_text.delta', 'response.reasoning_text.delta',
                                        'response.function_call_arguments.delta'}
                              and isinstance(payload.get('delta'), str) and bool(payload['delta']))
    response = payload.get('response') if isinstance(payload.get('response'), dict) else payload
    if response.get('object') == 'response' or event in {'response.completed', 'response.incomplete', 'response.failed'}:
        payload = dict(response)
        used = response.get('usage')
        if isinstance(used, dict):
            payload['usage'] = {'prompt_tokens': used.get('input_tokens'),
                                'completion_tokens': used.get('output_tokens'),
                                'prompt_tokens_details': used.get('input_tokens_details'),
                                'completion_tokens_details': used.get('output_tokens_details')}
        status = response.get('status')
        if status == 'completed':
            row['finish_reason'] = 'tool_calls' if any(
                isinstance(item, dict) and item.get('type') in {'function_call', 'custom_tool_call'}
                for item in response.get('output') or []) else 'stop'
        elif status == 'incomplete':
            row['finish_reason'] = {'max_output_tokens': 'length', 'content_filter': 'content_filter'}.get(
                (response.get('incomplete_details') or {}).get('reason'))
    name = public_name(payload.get('model'), model_map)
    if name:
        row['model'] = name
    usage = payload.get('usage')
    if isinstance(usage, dict):
        for native, key in [('prompt_tokens', 'prompt_tokens'), ('completion_tokens', 'output_tokens')]:
            if number(usage.get(native)):
                row[key] = usage[native]
        details = usage.get('prompt_tokens_details')
        if isinstance(details, dict) and number(details.get('cached_tokens')):
            row['cached_tokens'] = details['cached_tokens']
        if row['prompt_tokens'] is not None and row['cached_tokens'] is not None:
            row['uncached_prompt_tokens'] = max(0, row['prompt_tokens'] - row['cached_tokens'])
            row['prefix_cache_state'] = 'reused' if row['cached_tokens'] else 'no_prefix_reuse'
        if row['prompt_tokens'] is not None and row['output_tokens'] is not None:
            row['availability']['tokens'] = 'response_usage'
        details = usage.get('completion_tokens_details')
        if isinstance(details, dict) and number(details.get('reasoning_tokens')):
            row['reasoning_tokens'] = details['reasoning_tokens']
    timings = payload.get('timings')
    if isinstance(timings, dict):
        clean = {key: timings[key] for key in TIMINGS if number(timings.get(key))}
        row.setdefault('native_timings', {}).update(clean)
        for native, key, factor in [('prompt_ms', 'native_reported_prompt_seconds', .001),
                                    ('predicted_ms', 'native_reported_decode_seconds', .001),
                                    ('prompt_per_second', 'prefill_tok_s', 1),
                                    ('predicted_per_second', 'decode_tok_s', 1)]:
            if native in clean:
                row[key] = clean[native] * factor
        if timings.get('draft_kind') in {'dflash', 'dflash2', 'DFlash', 'DFlash2', 'mtp', 'speculative'}:
            row['draft_kind'] = timings['draft_kind']
        if clean.get('draft_n', 0) > 0 and 'draft_n_accepted' in clean:
            row['draft_acceptance_rate'] = clean['draft_n_accepted'] / clean['draft_n']
    visible = visible_response_delta
    for choice in payload.get('choices') or []:
        if not isinstance(choice, dict):
            continue
        if choice.get('finish_reason') in FINISH:
            row['finish_reason'] = choice['finish_reason']
        delta = choice.get('delta') or choice.get('message') or {}
        if not isinstance(delta, dict):
            continue
        visible |= any(isinstance(delta.get(k), str) and bool(delta[k])
                       for k in ('content', 'reasoning_content', 'reasoning'))
        for call in delta.get('tool_calls') or []:
            function = call.get('function', {}) if isinstance(call, dict) else {}
            if isinstance(function, dict):
                visible |= any(isinstance(function.get(k), str) and bool(function[k]) for k in ('name', 'arguments'))
    return visible


class PayloadObserver:
    """Incremental SSE parser: transport chunk boundaries and CRLF are arbitrary."""
    def __init__(self, row, model_map=None):
        self.row, self.model_map = row, model_map
        self.buffer = b''
        self.sse = False
        self.overflow = False
        self.dropping = False
        self.done = False
        self.first_visible = None

    def payload(self, raw, now):
        if raw.strip() == b'[DONE]':
            self.done = True
            return
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict) and payload.get('type') in {'response.completed', 'response.incomplete', 'response.failed'}:
                self.done = True
            if apply_payload(self.row, payload, self.model_map) and self.first_visible is None:
                self.first_visible = now
        except (ValueError, TypeError, AttributeError, RecursionError):
            pass

    def feed(self, body, now):
        if not self.sse:
            if len(self.buffer) + len(body) <= MAX_CAPTURE:
                self.buffer += body
            else:
                self.buffer = b''; self.overflow = True
            return
        # Split lines rather than retaining an entire generated response.
        for part in body.splitlines(keepends=True):
            if self.dropping:
                if part.rstrip(b'\r\n') == b'' and part.endswith(b'\n'):
                    self.dropping = False
                continue
            if len(self.buffer) + len(part) > MAX_CAPTURE:
                self.buffer = b''; self.dropping = True; self.overflow = True
                continue
            self.buffer += part
            # Preserve CRLF even when CR and LF are in different chunks.
            normalized = self.buffer.replace(b'\r\n', b'\n')
            while b'\n\n' in normalized:
                event, normalized = normalized.split(b'\n\n', 1)
                data = b'\n'.join(line[5:].lstrip(b' ') for line in event.split(b'\n') if line.startswith(b'data:'))
                if data:
                    self.payload(data, now)
            self.buffer = normalized

    def finish(self, now):
        if not self.sse and not self.overflow:
            self.payload(self.buffer, now)
        self.buffer = b''


class JsonlSink:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.path = self.directory / 'results.jsonl'

    def __call__(self, row):
        # Disk setup is inside the caller's fail-open write boundary, not ASGI
        # middleware construction: an unavailable log disk cannot stop service.
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        line = (json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode()
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)


async def include_stream_usage(scope, receive):
    """Request final native metrics without changing sampling or model defaults.

    Existing options are preserved. Invalid JSON/options and >64MiB bodies pass
    untouched. The native API already buffers JSON; this bounded wrapper releases
    its body references as soon as the wrapped app receives them.
    """
    messages, size = [], 0
    while True:
        message = await receive()
        messages.append(message)
        if message['type'] != 'http.request':
            break
        size += len(message.get('body', b''))
        if size > MAX_REQUEST_CAPTURE or not message.get('more_body', False):
            break
    if size <= MAX_REQUEST_CAPTURE and messages[-1]['type'] == 'http.request' and not messages[-1].get('more_body', False):
        try:
            body = b''.join(m.get('body', b'') for m in messages)
            payload = json.loads(body)
            options = payload.get('stream_options')
            valid_usage = options is None or (isinstance(options, dict) and
                ('include_usage' not in options or isinstance(options['include_usage'], bool)))
            if payload.get('stream') is True and valid_usage:
                payload['stream_options'] = {**(options or {}), 'include_usage': True}
                body = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode()
                messages = [{'type': 'http.request', 'body': body, 'more_body': False}]
                scope = {**scope, 'headers': [(k,v) for k,v in scope.get('headers', []) if k.lower() != b'content-length'] +
                         [(b'content-length', str(len(body)).encode())]}
        except (ValueError, TypeError, AttributeError, RecursionError):
            pass
    queued = iter(messages)
    async def replay():
        try:
            return next(queued)
        except StopIteration:
            return await receive()
    return scope, replay


class RequestMetricsMiddleware:
    def __init__(self, app, output_dir=None, *, sink=None, source='songe',
                 configuration=None, model_map=None, clock=None, ensure_stream_usage=True):
        self.app = app
        try:
            self.sink = sink if sink is not None else JsonlSink(output_dir)
        except Exception:
            self.sink = lambda row: None
        self.source, self.model_map = source, model_map or {}
        self.clock = clock or time.perf_counter
        self.ensure_stream_usage = ensure_stream_usage
        # Explicit configuration contract: numeric settings and trusted public IDs.
        self.configuration = {key: value for key, value in (configuration or {}).items()
                              if key in NUMERIC_SETTINGS and number(value)}
        for key in ('runtime_version', 'model_revision', 'model_sha256', 'adapter_revision', 'speculative_mode'):
            value = public_name((configuration or {}).get(key))
            if value:
                self.configuration[key] = value
        self.configuration['snapshot_sha256'] = hashlib.sha256(json.dumps(self.configuration, sort_keys=True).encode()).hexdigest()

    async def __call__(self, scope, receive, send):
        if scope.get('type') != 'http' or scope.get('path') not in {'/v1/chat/completions', '/v1/responses'} or scope.get('method') != 'POST':
            return await self.app(scope, receive, send)
        # Shared through translated Responses/stream-usage scope copies.
        scope.setdefault('songe_metrics', {})
        started = self.clock()
        row = base_row(self.source, self.configuration.copy())
        observer = PayloadObserver(row, self.model_map)
        complete = False
        completed_at = None
        done_forwarded = False
        disconnected = False
        request_buffer = bytearray()
        request_overflow = False

        async def observed_receive():
            nonlocal disconnected, request_overflow
            message = await receive()
            if message['type'] == 'http.disconnect':
                disconnected = True
            if message['type'] == 'http.request' and not request_overflow:
                body = message.get('body', b'')
                if len(request_buffer) + len(body) <= MAX_REQUEST_CAPTURE:
                    request_buffer.extend(body)
                else:
                    request_buffer.clear(); request_overflow = True
                if not message.get('more_body', False) and not request_overflow:
                    try:
                        payload = json.loads(request_buffer)
                        row['model'] = public_name(payload.get('model'), self.model_map)
                        row['request_settings'] = {k: payload[k] for k in NUMERIC_SETTINGS if number(payload.get(k))}
                        row['stream_requested'] = payload.get('stream') is True
                    except (ValueError, AttributeError, TypeError, RecursionError):
                        pass
                    request_buffer.clear()
            return message

        async def observed_send(message):
            nonlocal complete, completed_at, done_forwarded
            now = self.clock()
            contains_new_done = False
            try:
                if message['type'] == 'http.response.start':
                    row['http_status'] = message['status']
                    observer.sse = any(k.lower() == b'content-type' and b'text/event-stream' in v.lower()
                                       for k, v in message.get('headers', []))
                elif message['type'] == 'http.response.body':
                    done_before = observer.done
                    observer.feed(message.get('body', b''), now)
                    contains_new_done = observer.done and not done_before
                    if not message.get('more_body', False):
                        observer.finish(now)
            except Exception:
                row['availability']['parser'] = 'metrics_parse_failed'
            await send(message)
            if contains_new_done:
                done_forwarded = True
            if (message['type'] == 'http.response.body' and observer.sse and done_forwarded
                    and row['finish_reason'] and completed_at is None):
                # SSE clients commonly close after [DONE], before Starlette's
                # final empty body. The native terminal bytes were sent.
                completed_at = self.clock()
            if message['type'] == 'http.response.body' and not message.get('more_body', False):
                complete = True
                # Exclude ASGI application/background work after final body.
                completed_at = self.clock()

        failure = None
        try:
            if self.ensure_stream_usage and scope.get('path') == '/v1/chat/completions':
                scope, wrapped_receive = await include_stream_usage(scope, observed_receive)
            else:
                wrapped_receive = observed_receive
            await self.app(scope, wrapped_receive, observed_send)
        except BaseException as error:
            failure = 'cancelled' if isinstance(error, asyncio.CancelledError) else 'application_error'
            raise
        finally:
            request_buffer.clear()
            extra = scope.get('songe_metrics')
            if isinstance(extra, dict):
                for key in ('adapter_revision', 'model_revision', 'splash_revision'):
                    value = public_name(extra.get(key))
                    if value:
                        row['configuration'][key] = value
                if extra.get('serving_engine') in {'splash', 'native', 'burst'}:
                    row['configuration']['serving_engine'] = extra['serving_engine']
                    if extra['serving_engine'] == 'burst':
                        row['configuration']['speculative_mode'] = 'burst'
                    if extra['serving_engine'] == 'splash':
                        row['native_duration_source'] = 'splash_reported_elapsed_request_intervals'
                        row['native_prompt_scope'] = 'runtime_start_to_first_emission_includes_queue'
                        row['native_decode_scope'] = 'first_emission_to_done_excludes_first_speculative_block'
                if type(extra.get('learned_applied')) is bool:
                    row['configuration']['learned_applied'] = extra['learned_applied']
                if number(extra.get('model_ensure_seconds')):
                    row['model_ensure_seconds'] = extra['model_ensure_seconds']
                    row['model_ensure_scope'] = 'songe_ensure_model_wall_includes_checks_not_proof_of_cold_load'
                configuration = {k: v for k, v in row['configuration'].items() if k != 'snapshot_sha256'}
                row['configuration']['snapshot_sha256'] = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
            row['request_seconds'] = max(0, (completed_at if completed_at is not None else self.clock()) - started)
            if observer.first_visible is not None and observer.sse:
                row['server_ttft_seconds'] = max(0, observer.first_visible - started)
            else:
                row['availability']['ttft'] = 'no_visible_stream_delta' if observer.sse else 'nonstream_cannot_observe_first_token'
            good_http = isinstance(row['http_status'], int) and 200 <= row['http_status'] < 300
            terminal = good_http and bool(row['finish_reason']) and (
                done_forwarded if observer.sse else complete)
            row['asgi_body_complete'] = complete
            row['sse_done_observed'] = observer.done if observer.sse else None
            row['sse_done_forwarded'] = done_forwarded if observer.sse else None
            row['status'] = ('terminal_success' if terminal else failure or
                             ('disconnected' if disconnected else 'incomplete'))
            if row['http_status'] is not None and not good_http:
                row['status'] = 'http_error'
            row['reported_speed_eligible'] = bool(terminal and row['output_tokens'] and row['decode_tok_s'])
            if request_overflow:
                row['availability']['request_settings'] = 'request_exceeds_64MiB_capture_bound_input_forwarded_unchanged'
            if observer.overflow:
                row['availability']['capture'] = 'bounded_payload_overflow_some_metrics_missing'
            try:
                self.sink(row)
            except Exception:
                # A full/unavailable telemetry disk must never break an Agent call.
                pass


def backfill_database(database, sink, *, model_map=None):
    """Read-only history, deriving only fields the saved response retained.

    recorded_at-created includes async recording delay and is NOT request time.
    The query projects JSON metric leaves; request/response bodies never leave DB.
    IDs make imported rows idempotent when the caller uses a journal-aware sink.
    """
    connection = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        query = '''SELECT id,created,status,complete,
          json_extract(request,'$.model'),json_extract(response,'$.usage'),
          json_extract(response,'$.timings'),json_extract(response,'$.choices[0].finish_reason')
          FROM exchanges ORDER BY id'''
        for ident, created, status, complete, model, usage, timings, finish in connection.execute(query):
            row = base_row('songe_database')
            row.update(request_id=f'songe-exchange-{ident}', http_status=status,
                       model=public_name(model, model_map), source_exchange_id=ident,
                       observed_at=datetime.fromtimestamp(created, timezone.utc).isoformat(),
                       status='terminal_success' if complete and 200 <= status < 300 and finish in FINISH else 'incomplete',
                       ttft_scope='historical_not_recorded', total_scope='historical_not_recorded')
            row['availability'].update(ttft='not_recorded_in_database', total='recorded_at_includes_async_queue_delay')
            apply_payload(row, {'usage': json.loads(usage) if usage else None,
                                'timings': json.loads(timings) if timings else None,
                                'choices': [{'finish_reason': finish}]}, model_map)
            row['reported_speed_eligible'] = bool(row['status'] == 'terminal_success' and row['output_tokens'] and row['decode_tok_s'])
            sink(row)
    finally:
        connection.close()
