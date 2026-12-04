"""Explicit Inkling2 tokenizer/gate protocol; standard library only."""
import json
import re

tool_call_start = '<|message_model|>'
tool_call_end = '<|end_message|>'
THINK = '<|content_thinking|>'
TEXT = '<|content_text|>'
INVOKE = '<|content_invoke_tool_json|>'
_HEADER = re.compile(r'([^<]*)(<\|content_(thinking|text|invoke_tool_json)\|>)')
_BARE = re.compile(r'(?:[A-Za-z_][A-Za-z0-9_.:-]*)?[ \t]*<\|content_(?:thinking|text|invoke_tool_json)(?:\|>|$)')
_PARTIAL = re.compile(r'(?:[A-Za-z_][A-Za-z0-9_.:-]*)?[ \t]*<\|content_[a-z_]*$')
_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_.:-]*\Z')


def active(tokenizer):
    return bool(getattr(tokenizer, '_songe_inkling_protocol', False))


def configure_tokenizer(model, tokenizer):
    """Opt in by actual loaded architecture, never a path/display-name guess."""
    if getattr(model, 'model_type', None) not in {'inkling2', 'inkling2_loop'}:
        return tokenizer
    tokenizer._songe_inkling_protocol = True
    for public, value in [('tool_parser', parse_tool_call), ('tool_call_start', tool_call_start),
                          ('tool_call_end', tool_call_end)]:
        setattr(tokenizer, '_' + public, value)
        if not isinstance(getattr(type(tokenizer), public, None), property):
            setattr(tokenizer, public, value)
    tokenizer._tool_call_start_tokens = tuple(tokenizer.encode(tool_call_start, add_special_tokens=False))
    tokenizer._tool_call_end_tokens = tuple(tokenizer.encode(tool_call_end, add_special_tokens=False))
    tokenizer._think_start, tokenizer._think_end = THINK, tool_call_end
    tokenizer._think_start_tokens = tuple(tokenizer.encode(THINK, add_special_tokens=False))
    tokenizer._think_end_tokens = tuple(tokenizer.encode(tool_call_end, add_special_tokens=False))
    original = getattr(tokenizer, 'apply_chat_template', None)
    if callable(original) and not getattr(tokenizer, '_songe_inkling_template_wrapped', False):
        def chat_template(*args, **kwargs):
            # Songe's internal plain-text judges explicitly request this. Do
            # not alter the model's default0.9 effort or normal tool routing.
            off = kwargs.get('enable_thinking') is False
            if off:
                kwargs = dict(kwargs)
                kwargs['reasoning_effort'] = 'none'
            out = original(*args, **kwargs)
            if off and kwargs.get('add_generation_prompt') and not kwargs.get('tools'):
                opener = tool_call_start + TEXT
                if isinstance(out, str):
                    return out if out.endswith(opener) else out + opener
                if isinstance(out, list):
                    prefix = list(tokenizer.encode(opener, add_special_tokens=False))
                    return out if prefix and out[-len(prefix):] == prefix else out + prefix
                raise ValueError('Inkling judge prompt must be text or token IDs')
            return out
        tokenizer.apply_chat_template = chat_template
        tokenizer._songe_inkling_template_wrapped = True
    return tokenizer


def looks_framed(text):
    text = (text or '').lstrip()
    return text.startswith(tool_call_start) or bool(_BARE.match(text) or _PARTIAL.match(text))


def normalize(text):
    """A generated tail may omit a message opener already in its prompt."""
    text = text or ''
    tail = text.lstrip()
    if not tail.startswith(tool_call_start) and (_BARE.match(tail) or _PARTIAL.match(tail)):
        return tool_call_start + tail
    return text


def tool_marked(text):
    text = normalize(text)
    return any(_HEADER.match(part) and _HEADER.match(part).group(3) == 'invoke_tool_json'
               for part in text.split(tool_call_start)[1:])


def _object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('Duplicate key in Inkling tool JSON')
        out[key] = value
    return out


def _constant(_):
    raise ValueError('Non-finite number in Inkling tool JSON')


def parse_tool_call(segment, tools=None):
    """MLX-LM parser API: one frame interior -> [{name, arguments}] or []."""
    found = _HEADER.match(segment)
    if found is None:
        if '<|content_invoke_tool' in segment:
            raise ValueError('Incomplete Inkling tool content marker')
        return []
    if found.group(3) != 'invoke_tool_json':
        return []
    recipient = found.group(1).strip()
    call = json.loads(segment[found.end():], object_pairs_hook=_object, parse_constant=_constant)
    if not isinstance(call, dict) or not isinstance(call.get('name'), str) or not _NAME.fullmatch(call['name']):
        raise ValueError('Invalid Inkling tool name')
    if not isinstance(call.get('args'), dict):
        raise ValueError('Inkling tool args must be an object')
    if recipient != call['name']:
        raise ValueError('Inkling recipient and JSON tool name disagree')
    if tools is not None:
        known = {t.get('function', {}).get('name') for t in tools if isinstance(t, dict)}
        if call['name'] not in known:
            raise ValueError('Unknown Inkling tool name')
    return [{'name': call['name'], 'arguments': call['args']}]


def visible_text(text):
    """Only text-channel body is user prose; truncated thinking/tools stay hidden."""
    if not looks_framed(text):
        return text or ''
    rest = normalize(text).lstrip()
    shown = []
    while rest.startswith(tool_call_start):
        rest = rest[len(tool_call_start):]
        header = _HEADER.match(rest)
        if header is None:
            break
        body = rest[header.end():]
        value, separator, rest = body.partition(tool_call_end)
        if header.group(3) == 'text':
            shown.append(value)
        if not separator:
            break
        rest = rest.lstrip()
    return '\n'.join(shown).strip()
