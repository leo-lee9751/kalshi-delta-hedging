"""Rebuild the ordinary-word subset from the pinned ESDB/SCOWL source.

Download data/scowl-pre.txt from en-wl/wordlist tag rel-2026.02.25, then run:
    python scripts/build_practice_words.py --source path/to/scowl-pre.txt
The bundled wordlist-notices.txt retains the upstream license notices.
"""
import argparse
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    options = parser.parse_args()
    data_dir = Path(__file__).resolve().parents[1] / 'wordlink' / 'data'
    common = set((data_dir / 'common.txt').read_text().split())
    ordinary = set()
    for line in options.source.read_text(encoding='utf-8').splitlines():
        if ': ' not in line or line.startswith('#'):
            continue
        info, words = line.split(': ', 1)
        sizes = [int(s) for s in re.findall(r'(?:^|\s)(\d+)(?=\s|$)', info)]
        if not sizes or min(sizes) > 60:
            continue
        if re.search(r'<[^>]*(?:/upper|/person|/surname|/name|abbr)', words):
            continue
        words = re.sub(r'<[^>]*>|\{[^}]*\}', '', words.split('#', 1)[0])
        ordinary.update(w.upper() for w in re.findall(r"(?<![A-Za-z'’-])[a-z]+(?![A-Za-z'’-])", words))
    excluded = {'ABIGAIL', 'ABIGAILS', 'JANE', 'JANES', 'JOHN', 'JOHNS', 'JOHNNY',
                'JOHNNIES', 'JONES', 'JONESES', 'ROMEO', 'ROMEOS', 'PARIS', 'TONY', 'TROY'}
    accepted = (common & ordinary) - excluded
    (data_dir / 'practice-words.txt').write_text('\n'.join(sorted(accepted))+'\n', encoding='utf-8')
    print(f'{len(accepted)} ordinary words; {len(common-accepted)} uncommon/name entries removed')


if __name__ == '__main__':
    main()
