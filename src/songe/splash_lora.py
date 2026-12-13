"""Bounded, metadata-cached inspection of Splash's ordinary MLX LoRA format."""
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path


def identity(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


@lru_cache(maxsize=16)
def _digest(path, signature):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    if identity(path) != signature:
        raise ValueError('LoRA source changed during inspection')
    return h.hexdigest()


def inspect_adapter(base, adapter):
    config, weights = Path(adapter) / 'adapter_config.json', Path(adapter) / 'adapters.safetensors'
    signatures = (identity(Path(base) / 'config.json'), identity(config), identity(weights))
    return dict(_inspect(base, adapter, signatures))


@lru_cache(maxsize=16)
def _inspect(base, adapter, signatures):
    config, weights = Path(adapter) / 'adapter_config.json', Path(adapter) / 'adapters.safetensors'
    if signatures[0][2] > 1024 * 1024 or signatures[1][2] > 1024 * 1024 or signatures[2][2] > 1024**3:
        raise ValueError('Unsupported LoRA metadata or weights size')
    source = json.loads((Path(base) / 'config.json').read_text(encoding='utf-8'))
    if not isinstance(source, dict):
        raise ValueError('Unsupported model configuration')
    source = source.get('text_config', source)
    if not isinstance(source, dict):
        raise ValueError('Unsupported text configuration')
    # Several dense sizes use this type. Only the 27B layout has a matching Splash target.
    dense_27b = (source.get('model_type') == 'qwen3_5_text'
                 and source.get('num_hidden_layers') == 64 and source.get('hidden_size') == 5120
                 and source.get('num_attention_heads') == 24 and source.get('num_key_value_heads') == 4
                 and source.get('head_dim') == 256 and source.get('linear_num_value_heads') == 48)
    if not dense_27b and source.get('model_type') not in {'qwen4_moe_text', 'qwen4_exp'}:
        raise ValueError('Native Splash LoRA requires Qwen4 or Qwen3.8-27B')
    data = json.loads(config.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Unsupported adapter configuration')
    params = data.get('lora_parameters', {})
    if not isinstance(params, dict):
        raise ValueError('Unsupported LoRA parameters')
    rank, scale = params.get('rank'), params.get('scale')
    if (data.get('fine_tune_type') != 'lora' or type(rank) is not int or not 1 <= rank <= 256
            or type(scale) not in (int, float) or not abs(scale) <= 3.402823466e38 or not math.isfinite(scale)):
        raise ValueError('Unsupported ordinary MLX LoRA configuration')
    with weights.open('rb') as f:
        length = int.from_bytes(f.read(8), 'little')
        if not 2 <= length <= 1024 * 1024 or length + 8 > signatures[2][2]:
            raise ValueError('Invalid LoRA safetensors header')
        tensors = json.loads(f.read(length))
    if not isinstance(tensors, dict):
        raise ValueError('Unsupported safetensors header')
    modules = {}
    hidden = source['hidden_size']
    width = source['num_attention_heads'] * source['head_dim']
    conv = 2 * source['linear_num_key_heads'] * source['linear_key_head_dim'] + source['linear_num_value_heads'] * source['linear_value_head_dim']
    linear_width = source['linear_num_value_heads'] * source['linear_value_head_dim']
    full = {'q_proj': (hidden, 2 * width), 'k_proj': (hidden, source['num_key_value_heads'] * source['head_dim']),
            'v_proj': (hidden, source['num_key_value_heads'] * source['head_dim']), 'o_proj': (width, hidden)}
    linear = {'in_proj_qkv': (hidden, conv), 'in_proj_z': (hidden, linear_width),
              'in_proj_b': (hidden, source['linear_num_value_heads']), 'in_proj_a': (hidden, source['linear_num_value_heads']),
              'out_proj': (linear_width, hidden)}
    for name, tensor in tensors.items():
        if name == '__metadata__':
            continue
        if not isinstance(tensor, dict):
            raise ValueError('Unsupported safetensors tensor descriptor')
        match = re.fullmatch(r'(?:language_model\.model|model(?:\.language_model)?)\.layers\.(0|[1-9][0-9]*)\.(self_attn|linear_attn)\.([a-z_]+)\.lora_([ab])', name)
        if not match:
            raise ValueError('Unsupported LoRA projection')
        layer, mixer, projection, factor = match.groups()
        layer = int(layer)
        if layer >= source['num_hidden_layers']:
            raise ValueError('LoRA layer is outside the model')
        is_full = source['layer_types'][layer] == 'full_attention'
        dims = (full if is_full else linear).get(projection)
        if dims is None or mixer != ('self_attn' if is_full else 'linear_attn'):
            raise ValueError('LoRA projection does not match the layer')
        shape = [dims[0], rank] if factor == 'a' else [rank, dims[1]]
        if tensor.get('dtype') != 'F32' or tensor.get('shape') != shape:
            raise ValueError('Unsupported LoRA factor precision or shape')
        offsets = tensor.get('data_offsets', [])
        if (len(offsets) != 2 or any(type(n) is not int for n in offsets) or offsets[0] < 0
                or offsets[1] - offsets[0] != math.prod(shape) * 4 or offsets[1] > signatures[2][2] - length - 8):
            raise ValueError('Invalid LoRA factor extent')
        pair = modules.setdefault((layer, mixer, projection), set())
        if factor in pair:
            raise ValueError('Aliased LoRA factor')
        pair.add(factor)
    if not modules or any(pair != {'a', 'b'} for pair in modules.values()):
        raise ValueError('Incomplete LoRA factors')
    result = dict(path=adapter, rank=rank, scale=scale, modules=len(modules),
                  weights_sha256=_digest(str(weights), signatures[2]),
                  config_sha256=_digest(str(config), signatures[1]))
    if (identity(Path(base) / 'config.json'), identity(config), identity(weights)) != signatures:
        raise ValueError('LoRA source changed during inspection')
    return result
