"""Generate the publication figures and CSV tables from included derived data."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    output = args.output.resolve()
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    with tempfile.TemporaryDirectory(prefix='rankedmi-') as cache:
        env['MPLCONFIGDIR'] = str(Path(cache)/'matplotlib')
        for script, folder in [('make_figures', 'figures'), ('make_tables', 'tables')]:
            subprocess.run(
                [sys.executable, str(ROOT/'scripts'/(script+'.py')),
                 '--output', str(output/folder)],
                env=env, check=True,
            )
    print('Figures and tables saved to', output)


if __name__ == '__main__':
    main()
