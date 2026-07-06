#!/usr/bin/env python
"""BiCS-MVC main entry point.

Usage:
    python -m BiCS-MVC.main          # train on all datasets
    python -m BiCS-MVC.main NUSWIDE  # train on a specific dataset
"""
import sys
import json
import os

from .config import METHOD, TARGETS, RESULTS_DIR
from .dataset import MultiViewDataset
from .trainer import run_one


def main():
    # Select datasets: all, or specific ones passed as arguments
    if len(sys.argv) > 1:
        targets = [dn for dn in sys.argv[1:] if dn in TARGETS]
        if not targets:
            print(f'Unknown dataset(s): {sys.argv[1:]}. Available: {TARGETS}')
            return
    else:
        targets = TARGETS

    # Load existing results (resume support)
    result_file = os.path.join(RESULTS_DIR, f'{METHOD}_results.json')
    all_results = []
    if os.path.exists(result_file):
        with open(result_file) as f:
            all_results = json.load(f)
    done = {
        r['Dataset'] for r in all_results
        if r.get('Method') == METHOD and isinstance(r.get('ACC'), float)
    }

    for dn in targets:
        if dn in done:
            print(f'\n  {METHOD}:{dn} skip (already done)')
            continue

        try:
            print(f'\n===== {METHOD} on {dn} =====')
            ds = MultiViewDataset(dn)
            print(f'  Views:{ds.nv}  Samples:{ds.ns}  Classes:{ds.nc}  Dims:{ds.dims}')

            r = run_one(ds)
            r['Method'] = METHOD
            r['Dataset'] = dn
            all_results.append(r)

            if isinstance(r.get('ACC'), float):
                print(
                    f'  ACC={r["ACC"]*100:.1f}%  NMI={r["NMI"]*100:.1f}%  '
                    f'ARI={r["ARI"]*100:.1f}%  F-score={r["F-score"]*100:.1f}%  '
                    f'Time={r["Time(s)"]:.1f}s'
                )

        except Exception as e:
            print(f'  ERROR: {e}')
            import traceback
            traceback.print_exc()
            all_results.append({
                'Method': METHOD, 'Dataset': dn,
                'ACC': 'ERROR', 'NMI': 'ERROR', 'ARI': 'ERROR', 'F-score': 'ERROR',
                'Time(s)': str(e)[:80],
            })

        # Save after each dataset
        with open(result_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        with open(result_file.replace('.json', '.txt'), 'w', encoding='utf-8') as f:
            f.write('Method\tDataset\tACC\tNMI\tARI\tF-score\tTime(s)\n')
            for r in all_results:
                f.write(
                    f"{r['Method']}\t{r['Dataset']}\t"
                    f"{r.get('ACC', 0)}\t{r.get('NMI', 0)}\t"
                    f"{r.get('ARI', 0)}\t{r.get('F-score', 0)}\t"
                    f"{r.get('Time(s)', 0)}\n"
                )

    ok = sum(1 for r in all_results if r.get('Method') == METHOD and isinstance(r.get('ACC'), float))
    print(f'\n{METHOD}: {ok}/{len(targets)} done')


if __name__ == '__main__':
    main()
