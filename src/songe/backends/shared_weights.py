"""Value-verify and share frozen arrays during full-checkpoint evaluation.

Candidate modules and every differing parameter remain the actual checkpoint.
No accelerator imports at module load; this never approximates with an adapter.
"""
SHARING_POLICY = 'verified-equal-frozen-parameter-sharing-v1'


def share_verified_parameters(candidate, reference, *, mx, flatten, unflatten,
                              check=lambda: None):
    reference_arrays = dict(flatten(reference.parameters()))
    pending = dict(flatten(candidate.parameters()))
    # Process tied aliases together. A dictionary of all old candidate arrays,
    # or an unvisited tied alias, must not retain already-compared allocations.
    groups = {}
    for name in list(pending):
        groups.setdefault(id(pending[name]), []).append(name)
    stats = {'policy': SHARING_POLICY, 'shared_arrays': 0, 'shared_bytes': 0,
             'shared_parameters': 0, 'candidate_arrays': len(groups),
             'candidate_parameters': len(pending), 'different_arrays': 0,
             'peak_comparison_bytes': 0}
    for names in groups.values():
        check()
        target = pending[names[0]]
        all_shared = True
        for name in names:
            check()
            value = pending.pop(name)
            source = reference_arrays.get(name)
            compatible = (source is not None and value.shape == source.shape
                          and value.dtype == source.dtype)
            shared = compatible and bool(mx.array_equal(value, source).item())
            if shared:
                candidate.update(unflatten([(name, source)]))
                stats['shared_parameters'] += 1
            else:
                all_shared = False
            del value
        if all_shared:
            stats['shared_arrays'] += 1
            stats['shared_bytes'] += target.nbytes
        else:
            mx.eval(target)
            stats['different_arrays'] += 1
        stats['peak_comparison_bytes'] = max(stats['peak_comparison_bytes'], target.nbytes)
        del target
        # Release unused allocator buffers, never live arrays, prefix caches,
        # optimizer state or recorded experience.
        mx.clear_cache()
    mx.eval(candidate.parameters())
    return stats
