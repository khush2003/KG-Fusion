"""Analyze unsalvaged parse errors and attempt aggressive recovery."""
import re
import json
import sys
from pathlib import Path
from collections import Counter

LOG_PATH = "/root/KG_Fusion/data/results/zh_en/run_output.log"


def try_complete_json(fragment):
    """Try to close a truncated JSON fragment into valid JSON."""
    # Strip trailing single-quote from structlog
    fragment = fragment.rstrip("'").rstrip()

    # Try as-is first
    try:
        return json.loads(fragment)
    except json.JSONDecodeError:
        pass

    # Try progressively closing brackets/braces
    closers = [
        ']}',
        '"}]}',
        '""}}]}',
        '", "relation_alignments": []}',
        '"}, {"entity_alignments": []}',
    ]

    # More targeted: find where the JSON is truncated
    # Count open/close braces and brackets
    open_braces = fragment.count('{') - fragment.count('}')
    open_brackets = fragment.count('[') - fragment.count(']')

    # Try closing with the right number of braces/brackets
    suffix = ''
    # Check if we're mid-string (odd number of unescaped quotes after last key)
    in_string = False
    escaped = False
    for ch in fragment:
        if escaped:
            escaped = False
            continue
        if ch == '\\':
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string

    if in_string:
        suffix += '"'

    # Close remaining structures
    for _ in range(open_braces):
        suffix += '}'
    for _ in range(open_brackets):
        suffix += ']'

    if suffix:
        try:
            return json.loads(fragment + suffix)
        except json.JSONDecodeError:
            pass

    # Try truncating to last complete item in array
    # Find the last }, and close from there
    last_brace = fragment.rfind('},')
    if last_brace > 0:
        truncated = fragment[:last_brace + 1]
        open_b = truncated.count('[') - truncated.count(']')
        open_br = truncated.count('{') - truncated.count('}')
        suffix2 = '}' * open_br + ']' * open_b
        try:
            return json.loads(truncated + suffix2)
        except json.JSONDecodeError:
            pass

    # Last resort: find the last complete }, and try from there
    last_complete = fragment.rfind('}')
    if last_complete > 0:
        truncated = fragment[:last_complete + 1]
        open_b = truncated.count('[') - truncated.count(']')
        open_br = truncated.count('{') - truncated.count('}')
        suffix3 = '}' * max(0, open_br) + ']' * max(0, open_b)
        try:
            return json.loads(truncated + suffix3)
        except json.JSONDecodeError:
            pass

    return None


def extract_error_json(line):
    """Extract JSON fragment from a batch_pair_error log line."""
    # Pattern: error='Failed to parse AlignmentResponse from completion {JSON...
    m = re.search(r"Failed to parse AlignmentResponse from completion (\{.*)", line)
    if not m:
        return None
    raw = m.group(1)
    # structlog truncates and ends with a single quote + more fields
    # Try to find the end - look for known structlog field markers
    for marker in ["' errors_so_far=", "' pair_index="]:
        idx = raw.find(marker)
        if idx > 0:
            raw = raw[:idx]
            break
    return raw


def main():
    log_path = Path(LOG_PATH)

    # Collect all error lines
    error_lines = []
    with log_path.open(encoding="utf-8") as f:
        for line in f:
            if "batch_pair_error" in line and "Failed to parse" in line:
                error_lines.append(line.strip())

    # Also collect salvage_failed lines (these have the actual error text)
    salvage_failed_lines = []
    with log_path.open(encoding="utf-8") as f:
        for line in f:
            if "salvage_failed" in line:
                salvage_failed_lines.append(line.strip())

    print("Total batch_pair_errors with parse failures: %d" % len(error_lines))
    print("Total salvage_failed events: %d" % len(salvage_failed_lines))

    # Try to recover from error lines
    recovered = 0
    failed = 0
    total_alignments_recovered = 0
    truncation_lengths = []
    fail_samples = []

    for line in error_lines:
        fragment = extract_error_json(line)
        if not fragment:
            failed += 1
            fail_samples.append("NO_MATCH: " + line[:200])
            continue

        truncation_lengths.append(len(fragment))
        data = try_complete_json(fragment)

        if data is not None:
            ea = data.get("entity_alignments", [])
            # Filter empty items
            ea = [item for item in ea if isinstance(item, dict) and any(v for v in item.values())]
            total_alignments_recovered += len(ea)
            recovered += 1
        else:
            failed += 1
            if len(fail_samples) < 5:
                fail_samples.append("TAIL: ..." + fragment[-200:])

    print("\n" + "=" * 55)
    print("RECOVERY RESULTS")
    print("=" * 55)
    print("Recovered:  %d / %d (%.0f%%)" % (recovered, len(error_lines),
          recovered * 100 / len(error_lines) if error_lines else 0))
    print("Still failed: %d" % failed)
    print("Total entity alignments recovered: %d" % total_alignments_recovered)

    if truncation_lengths:
        print("\nJSON fragment lengths: min=%d max=%d mean=%d" % (
            min(truncation_lengths), max(truncation_lengths),
            sum(truncation_lengths) // len(truncation_lengths)))

    if fail_samples:
        print("\nFailed samples:")
        for i, s in enumerate(fail_samples[:5]):
            print("  [%d] %s" % (i, s[:300]))

    # Check if the error text in the log is actually truncated by structlog
    print("\n" + "=" * 55)
    print("STRUCTLOG TRUNCATION CHECK")
    print("=" * 55)
    # Check a salvage_failed line to see how much text we get
    if salvage_failed_lines:
        sample = salvage_failed_lines[0]
        m = re.search(r"error=.Failed to parse.*?from completion (\{.*)", sample)
        if m:
            frag = m.group(1)
            print("Salvage_failed line JSON fragment length: %d chars" % len(frag))
            print("Last 100 chars: ...%s" % frag[-100:])
            # Is it truncated?
            try:
                json.loads(frag)
                print("STATUS: Complete JSON (not truncated)")
            except json.JSONDecodeError as e:
                print("STATUS: Truncated JSON - %s" % str(e)[:100])
        else:
            print("Could not extract JSON from salvage_failed line")
    else:
        print("No salvage_failed lines found")


if __name__ == "__main__":
    main()
