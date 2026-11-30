"""Release-labelled local astrometric reference catalogues.

The preferred hg234 table supplies an anchor; discovering it does not activate
any catalogue likelihood or import its covariance as a prior.
"""

from numbers import Integral
from pathlib import Path
import re

import pandas as pd


CATALOGUE_PATTERNS = ('*_catalogue.hg234', '*_hipgaia.hg123')
_CATALOGUES = {'HIPP2', 'GDR2', 'GDR3', 'GDR4'}


def catalogue_name(value):
    text = str(value).strip().upper().replace(' ', '').replace('_', '').replace('-', '')
    return {'HIP': 'HIPP2', 'HIP2': 'HIPP2', 'HIPP': 'HIPP2',
            'HIPPARCOS2': 'HIPP2', 'GAIADR2': 'GDR2', 'GAIADR3': 'GDR3',
            'GAIADR4': 'GDR4'}.get(text, text)


def find_catalogue_table(directory):
    """Select the preferred table without falling back after a parse error."""
    directory = Path(directory)
    for pattern in CATALOGUE_PATTERNS:
        paths = sorted(p for p in directory.glob(pattern) if p.is_file())
        if len(paths) > 1:
            raise ValueError('Ambiguous astrometry reference tables: ' + ', '.join(map(str, paths)))
        if paths:
            return paths[0]
    return None


def read_catalogue_table(path):
    """Return the table and explicit row names, keeping identifiers exact."""
    path = Path(path)
    preferred = path.suffix.lower() == '.hg234'
    try:
        table = pd.read_csv(path, sep=r'\s+', dtype={
            'ID': str, 'source_id': str, 'gdr4_source_id': str})
    except (ValueError, OSError) as exc:
        raise ValueError('Invalid astrometry catalogue ' + str(path) + ': ' + str(exc)) from exc
    table.columns = table.columns.astype(str).str.strip()
    labels = next((key for key in ('catalog', 'source_catalog') if key in table), None)
    if labels:
        names = [catalogue_name(value) for value in table[labels]]
        if 'catalog' in table and 'source_catalog' in table:
            secondary = [catalogue_name(value) for value in table['source_catalog']]
            if names != secondary:
                raise ValueError('Conflicting catalog/source_catalog release labels in ' + str(path))
    elif not preferred and len(table) == 3:
        names = ['HIPP2', 'GDR2', 'GDR3']
    else:
        raise ValueError('Catalogue table needs an explicit catalog or source_catalog column: ' + str(path))
    if len(names) != len(set(names)):
        raise ValueError('Duplicate solution names in ' + str(path))
    if set(names) - _CATALOGUES:
        raise ValueError('Unknown catalogue release labels in ' + str(path))
    if preferred and 'GDR4' not in names:
        raise ValueError('Preferred catalogue.hg234 requires a GDR4 row: ' + str(path))
    if preferred:
        row = table.iloc[names.index('GDR4')]
        try:
            pipeline = float(row.get('astro_pipeline'))
        except (TypeError, ValueError):
            pipeline = None
        if pipeline != 3:
            raise ValueError('GDR4 catalogue reference requires astro_pipeline=3: ' + str(path))
        reliability = str(row.get('unreliable_astrometry', '')).strip().lower()
        if reliability not in ('false', 'f', '0'):
            raise ValueError('GDR4 catalogue reference requires unreliable_astrometry explicitly false: ' + str(path))
        for key, expected in (('ref_epoch_format', 'jd'), ('ref_epoch_timescale', 'tcb')):
            if key in row and str(row[key]).strip().lower() != expected:
                raise ValueError('GDR4 catalogue ' + key + ' must be ' + expected + ': ' + str(path))
    return table, names


def exact_gaia_id(value):
    """Accept exact decimal identifiers, never float-rounded Gaia identifiers."""
    if isinstance(value, bool) or not isinstance(value, (str, Integral)):
        raise ValueError('Gaia source_id must be an exact integer or decimal string')
    text = str(value).strip()
    if not re.fullmatch(r'[0-9]+', text):
        raise ValueError('Gaia source_id must be an exact integer or decimal string')
    return int(text)


def gaia_reference_id(reference, name=None, require_older_association=True):
    """Resolve only a release-local or explicitly associated DR4 identifier."""
    explicit = reference.get('gdr4_source_id')
    if explicit is not None and not pd.isna(explicit):
        return exact_gaia_id(explicit)
    name = catalogue_name(name or reference.get('catalog') or reference.get('source_catalog') or '')
    if name in ('GDR2', 'GDR3'):
        if require_older_association:
            raise ValueError('A ' + name + ' source ID does not establish Gaia DR4 identity; '
                             'supply an evidenced gdr4_source_id or a GDR4 catalogue reference')
        return None
    if name == 'HIPP2':
        return None
    keys = ('source_id', 'ID') if name == 'GDR4' else ('source_id',)
    values = [exact_gaia_id(reference[key]) for key in keys
              if key in reference and reference[key] is not None and not pd.isna(reference[key])]
    if len(set(values)) > 1:
        raise ValueError('Conflicting Gaia source_id and ID in reference')
    return values[0] if values else None
