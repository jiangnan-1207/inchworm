"""Paired window diagnostics; speculative branches never alter the backbone."""
from math import isfinite
from statistics import mean

from inchworm_core import Config, trigger


def observe(backend, initial, length, sample_main, sample_retry, sample_candidate,
            on_check, config=Config()):
    config.validate()
    if length < 1 or config.max_backtracks is not None:
        raise ValueError("Positive length and uncapped checks required")

    def predict(state):
        p = backend.predict(state)
        if not isfinite(p.entropy) or p.entropy < 0:
            raise ValueError("Invalid entropy")
        return p

    def suffix(prediction, first_token, end, draw):
        zs, hs = [int(first_token)], [prediction.entropy]
        state = backend.append(prediction, first_token)
        for _ in range(end - 1):
            p = predict(state)
            z = draw(p)
            zs.append(int(z))
            hs.append(p.entropy)
            state = backend.append(p, z)
        return zs, hs

    tokens, entropies, records = [], [], []
    state, slow, checks = initial, 0, 0
    while len(tokens) < length:
        prediction = predict(state)
        token = int(sample_main(prediction))
        tokens.append(token)
        entropies.append(prediction.entropy)
        state = backend.append(prediction, token)
        fast = len(tokens)
        if fast <= config.warmup:
            slow = fast
            continue
        records.append(prediction)
        fired, diagnostics = trigger(entropies, slow, config)
        if fired:
            original_z, original_h = tokens[slow:fast], entropies[slow:fast]
            # Resample the FIRST token as well, from the same original prefix.
            retry_z, retry_h = suffix(records[0], sample_retry(records[0]),
                                      fast - slow, sample_retry)
            sites = sorted(range(slow, fast), key=lambda i: (-entropies[i], i))[:config.positions]
            candidates = []
            for site in sites:
                p = records[site - slow]
                for alt in backend.alternatives(p, tokens[site], config.alternatives):
                    zs, hs = suffix(p, alt, fast - site, sample_candidate)
                    zs = tokens[slow:site] + zs
                    hs = entropies[slow:site] + hs
                    candidates.append({
                        "id": len(candidates), "site_position_1based": site + 1,
                        "original_token_id": tokens[site], "alternative_token_id": int(alt),
                        "tokens": zs, "entropies": hs, "mean_entropy": mean(hs),
                    })
            if not candidates:
                raise ValueError("No candidates")
            winner = min(candidates, key=lambda c: (c["mean_entropy"], c["id"]))
            checks += 1
            on_check({
                "check": checks, "slow": slow, "fast": fast,
                "window_positions_1based": list(range(slow + 1, fast + 1)),
                "window_length": fast - slow,
                "trigger_position_1based": fast, "trigger_token_id": tokens[-1],
                "trigger": diagnostics,
                "original_tokens": original_z, "original_entropies": original_h,
                "original_mean_entropy": mean(original_h),
                "retry_tokens": retry_z, "retry_entropies": retry_h,
                "retry_mean_entropy": mean(retry_h),
                "candidate_sites_1based": [i + 1 for i in sites],
                "candidates": candidates, "selected_candidate_id": winner["id"],
                "search_mean_entropy": winner["mean_entropy"],
                "original_minus_retry": mean(original_h) - mean(retry_h),
                "original_minus_search": mean(original_h) - winner["mean_entropy"],
                "retry_minus_search": mean(retry_h) - winner["mean_entropy"],
                "main_path": "original",
            })
            # No candidate state/token/cache is ever installed into the main path.
            slow = fast
            records.clear()
        elif fast - slow >= config.max_window or fast == length:
            slow = fast
            records.clear()
    return tokens, entropies


def summarize(events, length):
    covered = {p for e in events for p in e["window_positions_1based"]}
    positions = [e["trigger_position_1based"] for e in events]

    def stats(rows):
        result = {"windows": len(rows), "covered_tokens": sum(e["window_length"] for e in rows)}
        for name in ("original", "retry", "search"):
            values = [e[name + "_mean_entropy"] for e in rows]
            result[name + "_window_mean_entropy"] = mean(values) if values else None
            result[name + "_token_weighted_entropy"] = (
                sum(e[name + "_mean_entropy"] * e["window_length"] for e in rows)
                / result["covered_tokens"] if rows else None)
        for left, right in (("retry", "original"), ("search", "original"), ("search", "retry")):
            diffs = [e[left + "_mean_entropy"] - e[right + "_mean_entropy"] for e in rows]
            result[left + "_vs_" + right] = {
                "lower": sum(d < 0 for d in diffs), "equal": sum(d == 0 for d in diffs),
                "higher": sum(d > 0 for d in diffs), "mean_delta": mean(diffs) if diffs else None,
            }
        return result

    return {
        "image_tokens": length, "checks": len(events),
        "trigger_positions_1based": positions,
        "trigger_token_ids": [e["trigger_token_id"] for e in events],
        "trigger_position_fraction": len(set(positions)) / length,
        "window_covered_tokens": len(covered), "window_coverage_fraction": len(covered) / length,
        "actual_main_path_replacements": 0,
        "all_windows": stats(events),
        "single_token_windows": stats([e for e in events if e["window_length"] == 1]),
        "multi_token_windows": stats([e for e in events if e["window_length"] > 1]),
    }
