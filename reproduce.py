"""Reproduce the paper tables and figures, optionally replaying window-level results."""

import argparse
import json
from pathlib import Path

from verify import WindowData
from windowing import ROOT
from windowing.tables import targets, verify_figures, write_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='esin-window-data.zip or the extracted esin-window-data directory')
    parser.add_argument('--intervals', choices=['primary', 'figures'], help='Replay paired resampling on saved predictions')
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    parser.add_argument('--formats', nargs='+', choices=['pdf', 'png', 'svg', 'eps', 'tiff'], default=['pdf', 'png'])
    parser.add_argument('--no-figures', action='store_true')
    options = parser.parse_args()
    if options.intervals and not options.data:
        parser.error('--intervals requires --data')
    output = options.out
    output.mkdir(exist_ok=True, parents=True)
    records, seeds = targets()
    verify_figures(records)
    write_tables(output, records)
    report = {'main_tables': 3, 'summary_comparisons': len(records), 'summary_seed_pairs': len(seeds),
              'unverified_lower_endpoint': 'CEED Z, 20 epochs, [27,29.93] s', 'intervals': 'archived'}
    if options.data:
        from windowing.analysis import replay
        data = WindowData(options.data)
        report['window_replay'] = replay(data, records, seeds, output)
        if options.intervals:
            from windowing.intervals import replay_intervals
            report['intervals'] = replay_intervals(data, records, options.intervals, output)
    if not options.no_figures:
        from windowing.figures import render
        render(output / 'figures', options.formats)
        report['figures'] = {'count': 5, 'formats': options.formats}
    summary = json.dumps(report, indent=2)
    (output / 'verification.json').write_text(summary + '\n', encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()
