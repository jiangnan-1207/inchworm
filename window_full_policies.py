"""Full-image policies with explicit window entropy and adoption records."""
from math import isfinite
from statistics import mean
from inchworm_core import Config, trigger

METHODS = ('backbone', 'retry_guard', 'search_mean', 'search_lookahead')
# Keep the published four-policy array and its indexing intact.
EXPERIMENT_D = 'search_mean_guard'


def generate(backend, initial, length, method, sample_main, sample_branch, config=Config(),
             *, min_gain=0.0):
    config.validate()
    if not isfinite(min_gain) or min_gain < 0 or (min_gain and method != EXPERIMENT_D):
        raise ValueError('A nonnegative gain threshold applies only to guarded mean search')
    if method not in (*METHODS, EXPERIMENT_D) or length < 1 or config.max_backtracks is not None:
        raise ValueError('Invalid policy/length/cap')
    state, slow = initial, 0
    tokens, entropies, records, events = [], [], [], []

    def predict(state):
        p = backend.predict(state)
        if not isfinite(p.entropy) or p.entropy < 0:
            raise ValueError('Invalid entropy')
        return p

    while len(tokens) < length:
        p = predict(state)
        z = int(sample_main(p))
        tokens.append(z)
        entropies.append(p.entropy)
        state = backend.append(p, z)
        fast = len(tokens)
        if fast <= config.warmup:
            slow = fast
            continue
        records.append(p)
        fired, diagnostics = trigger(entropies, slow, config)
        if not fired:
            if fast - slow >= config.max_window or fast == length:
                slow = fast
                records.clear()
            continue

        old_z, old_h = tokens[slow:fast], entropies[slow:fast]
        original_mean = mean(old_h)
        candidates, survivors = [], []
        selected_mean, selected_z, selected_id = original_mean, old_z, None
        selected, retry_mean = 'original', None
        if method != 'backbone':
            sites = ([slow] if method == 'retry_guard' else
                     sorted(range(slow, fast), key=lambda i: (-entropies[i], i))[:config.positions])
            for site in sites:
                original = records[site - slow]
                alternatives = ([sample_branch(original)] if method == 'retry_guard' else
                                backend.alternatives(original, tokens[site], config.alternatives))
                for alt in alternatives:
                    zs, hs = tokens[slow:site] + [int(alt)], entropies[slow:site + 1].copy()
                    branch = backend.append(original, alt)
                    for _ in range(site + 1, fast):
                        bp = predict(branch)
                        bz = int(sample_branch(bp))
                        zs.append(bz)
                        hs.append(bp.entropy)
                        branch = backend.append(bp, bz)
                    c = {'id': len(candidates), 'position': site + 1, 'alternative': int(alt),
                         'mean_entropy': mean(hs), 'tokens': zs, 'entropies': hs,
                         'lookahead_entropy': None, 'score': None}
                    candidates.append(c)
                    survivors.append({**c, 'state': branch})
                    survivors.sort(key=lambda c: (c['mean_entropy'], c['id']))
                    del survivors[config.survivors if method == 'search_lookahead' else 1:]
            if not survivors:
                raise ValueError('No candidates')
            for c in survivors:
                if method == 'search_lookahead' and fast < length:
                    lookahead = predict(c['state'])
                    c['lookahead_entropy'] = lookahead.entropy
                    c['score'] = config.mean_weight*c['mean_entropy'] + (1-config.mean_weight)*lookahead.entropy
                    c['state'] = backend.ready(lookahead)
                else:
                    c['score'] = c['mean_entropy']
                candidates[c['id']]['lookahead_entropy'] = c['lookahead_entropy']
                candidates[c['id']]['score'] = c['score']
            winner = min(survivors, key=lambda c: (c['score'], c['id']))
            if method == 'retry_guard':
                retry_mean = winner['mean_entropy']
            # D reuses search_mean's proposals, suffix draws and ranking. On a
            # tie or rejection, leave the original state (including KV) intact.
            guarded = method in ('retry_guard', EXPERIMENT_D)
            if not guarded or original_mean - winner['mean_entropy'] > min_gain:
                tokens[slow:fast], entropies[slow:fast] = winner['tokens'], winner['entropies']
                state = winner['state']
                selected, selected_id = 'candidate', winner['id']
                selected_mean, selected_z = winner['mean_entropy'], winner['tokens']
            del winner, branch, original, c
            survivors.clear()
        events.append({
            'slow': slow, 'fast': fast, 'window_length': fast-slow, 'trigger': diagnostics,
            'trigger_position_1based': fast, 'trigger_token_id': old_z[-1],
            'original_tokens': old_z, 'original_entropies': old_h,
            'original_mean_entropy': original_mean, 'retry_mean_entropy': retry_mean,
            'selected_tokens': selected_z, 'selected_mean_entropy': selected_mean,
            'selected': selected, 'selected_id': selected_id, 'candidates': candidates,
            'terminal_mean_only': method == 'search_lookahead' and fast == length,
        })
        slow = fast
        records.clear()
    return tokens, entropies, events


def summarize(events, length):
    # Trigger windows are disjoint because slow advances to fast after every check.
    covered = sum(e['window_length'] for e in events)
    retry_events = [e for e in events if e['retry_mean_entropy'] is not None]
    return {'checks': len(events), 'trigger_position_fraction': len(events)/length,
            'window_coverage_fraction': covered/length, 'covered_tokens': covered,
            'adopted_candidates': sum(e['selected'] == 'candidate' for e in events),
            'kept_original': sum(e['selected'] == 'original' for e in events),
            'changed_windows': sum(e['original_tokens'] != e['selected_tokens'] for e in events),
            'original_window_entropy_sum': sum(e['original_mean_entropy'] for e in events),
            'selected_window_entropy_sum': sum(e['selected_mean_entropy'] for e in events),
            'retry_window_entropy_sum': sum(e['retry_mean_entropy'] for e in retry_events),
            'retry_windows': len(retry_events)}
