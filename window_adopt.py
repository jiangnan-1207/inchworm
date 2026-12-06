"""Continue with the selected path; unlike shadow diagnostics, edits are adopted."""
from math import isfinite
from statistics import mean
from inchworm_core import Config, trigger

METHODS = ("backbone", "retry_always", "search_mean")


def generate(backend, initial, length, method, sample_main, sample_branch,
             config=Config()):
    config.validate()
    if method not in METHODS or length < 1 or config.max_backtracks is not None:
        raise ValueError("Invalid strategy, length, or backtrack cap")
    state, slow = initial, 0
    tokens, entropies, records, events = [], [], [], []

    def predict(state):
        p = backend.predict(state)
        if not isfinite(p.entropy) or p.entropy < 0:
            raise ValueError("Invalid entropy")
        return p

    while len(tokens) < length:
        p = predict(state)
        token = int(sample_main(p))
        tokens.append(token)
        entropies.append(p.entropy)
        state = backend.append(p, token)
        fast = len(tokens)
        if method == "backbone" or fast <= config.warmup:
            slow = fast
            continue
        records.append(p)
        fired, diagnostics = trigger(entropies, slow, config)
        if not fired:
            if fast - slow >= config.max_window or fast == length:
                slow = fast
                records.clear()
            continue
        old_tokens, old_h = tokens[slow:fast], entropies[slow:fast]
        sites = ([slow] if method == "retry_always" else
                 sorted(range(slow, fast), key=lambda i: (-entropies[i], i))[:config.positions])
        best, candidates = None, []
        for site in sites:
            original = records[site - slow]
            alternatives = ([sample_branch(original)] if method == "retry_always" else
                            backend.alternatives(original, tokens[site], config.alternatives))
            for alt in alternatives:
                zs, hs = tokens[slow:site] + [int(alt)], entropies[slow:site + 1].copy()
                branch = backend.append(original, alt)
                for _ in range(site + 1, fast):
                    bp = predict(branch)
                    z = int(sample_branch(bp))
                    zs.append(z)
                    hs.append(bp.entropy)
                    branch = backend.append(bp, z)
                candidate = {"id": len(candidates), "position": site + 1,
                             "alternative": int(alt), "mean_entropy": mean(hs)}
                candidates.append(candidate)
                if best is None or candidate["mean_entropy"] < best["mean_entropy"]:
                    best = {**candidate, "tokens": zs, "entropies": hs, "state": branch}
        if best is None:
            raise ValueError("No candidate")
        tokens[slow:fast], entropies[slow:fast], state = best["tokens"], best["entropies"], best["state"]
        events.append({"slow": slow, "fast": fast, "trigger": diagnostics,
                       "original_tokens": old_tokens, "selected_tokens": best["tokens"],
                       "original_mean_entropy": mean(old_h), "selected_mean_entropy": best["mean_entropy"],
                       "selected_id": best["id"], "candidates": candidates})
        slow = fast
        records.clear()
        del best, branch, original
    return tokens, entropies, events
