#!/usr/bin/env python3
"""Make an isolated synchrotron-only copy of the configured CPU source."""
from pathlib import Path
import argparse
import os
import difflib
import hashlib
import json
import shutil

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', type=Path, default=Path(os.environ.get('IGRMONTY_SOURCE', str(Path(__file__).resolve().parents[2]/'external/igrmonty'))))
args = p.parse_args()
out = Path(__file__).resolve().parents[2]/'work/synchrotron-bondi'
dest = out/'igrmonty-synch-src'
if dest.exists():
    assert (dest/'SYNCH_CONFIGURED').exists(), 'Existing source is not our configured copy'
else:
    dest.mkdir(parents=True)
    for name in ['src', 'model', 'test']:
        shutil.copytree(args.source/name, dest/name)
    for name in ['CMakeLists.txt', 'source-version.json', 'README.md', 'LICENSE']:
        if (args.source/name).is_file():
            shutil.copy2(args.source/name, dest/name)
changes = []
for name, pairs in {
    'model/iharm/model.h': [('#define SYNCHROTRON (0)', '#define SYNCHROTRON (1)'),
                           ('#define BREMSSTRAHLUNG (2)', '#define BREMSSTRAHLUNG (0)')],
    'CMakeLists.txt': [('NOTES=pureH_fixed_ratio_brems2', 'NOTES=pureH_fixed_ratio_synch_only')],
    'src/par.c': [('read_param(line, "seed", &(params->seed), TYPE_DBL);',
                  'read_param(line, "seed", &(params->seed), TYPE_INT);')],
    'src/random.c': [('  //gsl_rng = (gsl_rng*)malloc_rank1(nthreads, sizeof(gsl_rng*));',
                     '  fprintf(stderr, "Monte Carlo RNG seed: %d\\n", seed);\n  //gsl_rng = (gsl_rng*)malloc_rank1(nthreads, sizeof(gsl_rng*));')],
}.items():
    path = dest/name
    before = after = path.read_text()
    for old, new in pairs:
        if new in after:
            continue
        assert after.count(old) == 1, (name, old)
        after = after.replace(old, new)
    path.write_text(after)
    original=(args.source/name).read_text()
    changes.extend(difflib.unified_diff(original.splitlines(True), after.splitlines(True),
                                      fromfile='a/'+name, tofile='b/'+name))
(out/'synchrotron-only.patch').write_text(''.join(changes))
(dest/'SYNCH_CONFIGURED').write_text('SYNCHROTRON=1 BREMSSTRAHLUNG=0 COMPTON=0; thermal pure H\n')
(out/'source-manifest.json').write_text(json.dumps({
    'copied_from': str(args.source),
    'base_version': json.loads((args.source/'source-version.json').read_text()),
    'files_sha256': {str(f.relative_to(dest)): hashlib.sha256(f.read_bytes()).hexdigest()
                     for f in sorted(dest.rglob('*')) if f.is_file()},
}, indent=2)+'\n')
print('Prepared:', dest)
