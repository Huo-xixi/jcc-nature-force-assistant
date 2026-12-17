"""Build a version-pinned identity database from existing resources, without labels."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import urllib.request
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from vision.piece_pipeline.common import PROJECT, sha256, write_json

OUTPUT = PROJECT / 'artifacts/auto_identity_20261115'
MANIFEST = PROJECT / 'vision/shop_manifest.json'
COPILOT = PROJECT.parent / 'TFT-Copilot-Test'
VERSION = 's18__18_18_4'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fetch_small(url, limit=4 * 1024 * 1024):
    """Only the manifest's public host, HTTPS and static paths; never /api/."""
    parsed = urlsplit(url)
    if parsed.scheme != 'https' or parsed.netloc != 'jcc.np5.top' or '/api/' in parsed.path:
        raise ValueError('Only the pinned public static catalog host is permitted')
    request = urllib.request.Request(url, headers={'User-Agent': 'GoldenSpatulaAI-course-research/1.0'})
    with urllib.request.urlopen(request, timeout=20) as response:
        if urlsplit(response.url).netloc != parsed.netloc:
            raise ValueError('Unexpected source redirect')
        raw = response.read(limit + 1)
        if len(raw) > limit:
            raise ValueError('Source exceeds bounded download size')
        return raw, dict(url=url, final_url=response.url, status=response.status,
                         bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                         fetched_utc=datetime.now(timezone.utc).isoformat())


def refresh_index(output=OUTPUT):
    manifest = read(MANIFEST)
    robots, robots_evidence = fetch_small('https://jcc.np5.top/robots.txt', 65536)
    policy = RobotFileParser()
    policy.parse(robots.decode('utf-8').splitlines())
    if not policy.can_fetch('GoldenSpatulaAI-course-research/1.0', manifest['source_data_url']):
        raise ValueError('Source robots policy disallows the versioned index')
    raw, evidence = fetch_small(manifest['source_data_url'])
    data = json.loads(raw)
    if data.get('version_id') != VERSION or data.get('season_id') != 's18':
        raise ValueError('Unexpected source season/version; refusing to replace the catalog')
    # Save a content-addressed immutable snapshot, never replace earlier evidence.
    base = Path(output) / 'sources' / evidence['sha256']
    base.mkdir(parents=True, exist_ok=True)
    (base / 'index.json').write_bytes(raw)
    (base / 'robots.txt').write_bytes(robots)
    write_json(base / 'http_evidence.json', dict(index=evidence, robots=robots_evidence))
    return base / 'index.json'


def build(output=OUTPUT, source_index=None, copilot=COPILOT):
    output, copilot = Path(output), Path(copilot)
    manifest = read(MANIFEST)
    if manifest.get('dataset_version') != VERSION:
        raise ValueError('Unrecognized local version; explicit migration required')
    snapshots = sorted((output / 'sources').glob('*/index.json'))
    source_index = Path(source_index) if source_index else (snapshots[-1] if snapshots else None)
    index = read(source_index) if source_index else None
    if index and (index.get('version_id') != VERSION or index.get('season_id') != 's18'):
        raise ValueError('Source version mismatch')
    source_rows = {str(x['id']): x for x in index['champions']} if index else {}
    foreign_path = copilot / 'data/packs/set18/champions.json'
    foreign = read(foreign_path) if foreign_path.is_file() else []
    heroes = []
    for row in manifest['champions']:
        identity = str(row['id'])
        if not identity.isdigit():
            raise ValueError('Unsafe resource id')
        image = (PROJECT / 'vision' / row['template']).resolve()
        if not image.is_relative_to((PROJECT / 'vision/templates').resolve()) or not image.is_file():
            raise ValueError('Missing or unsafe local artwork')
        remote = source_rows.get(identity)
        if index and (not remote or remote['name'] != row['name'] or int(remote['cost']) != row['cost']):
            raise ValueError(f'Source ID/name/cost mismatch: {identity}')
        matches = [x for x in foreign if x['name'] == row['name'] and int(x['cost']) == row['cost']]
        heroes.append(dict(uid=f'jcc:{VERSION}:{identity}', hero_id=identity, name=row['name'], cost=row['cost'],
            game='金铲铲之战', season='S18', version=manifest['version'], source_game_version=index.get('game_version') if index else None,
            dataset_version=VERSION, reference_domain='shop_artwork', reference_image=str(image),
            resource_path=row['template'], image_sha256=sha256(image), source_image=row['source_image'],
            source_index=str(source_index) if source_index else None, source_url=manifest['source_url'],
            mapping_basis='versioned_static_index_id_name_cost' if index else 'existing_manifest_id_name_cost',
            source_status='community_metadata_cross_checked' if index else 'offline_existing_manifest',
            mapping_confidence=1.0, confidence_semantics='deterministic_metadata_agreement_not_recognition_accuracy',
            identity_origin='resource_metadata', is_pseudo_label=False,
            compatible_api_names=[x['apiName'] for x in matches],
            source_fields={k: remote.get(k) for k in ('icon', 'card', 'splash', 'availability')} if remote else {}))
    if len({x['uid'] for x in heroes}) != len(heroes):
        raise ValueError('Duplicate hero IDs')
    meta_path = copilot / 'vision/onnx/meta.json'
    meta = read(meta_path) if meta_path.is_file() else {}
    by_api = {x['apiName']: x for x in foreign}
    aliases = {'DA_18_EliseSpider': '伊莉丝', 'DA_18_GnarBig': '纳尔',
               'DA_NidaleeCougar18_AD': '奈德丽'}
    mapping = []
    for api in meta.get('identity', {}).get('classes', []):
        name = by_api.get(api, {}).get('name') or aliases.get(api)
        candidates = [x for x in heroes if api in x['compatible_api_names']]
        # A same-name multi-form class must not arbitrarily pick one numeric ID.
        if not candidates and api in aliases:
            candidates = [x for x in heroes if x['name'] == name]
        mapping.append(dict(api_name=api, name=name, hero_id=candidates[0]['hero_id'] if len(candidates) == 1 else None,
            candidate_ids=[x['hero_id'] for x in candidates],
            usable=bool(name and len(candidates) == 1),
            basis='unique_name_cost_in_same_set_metadata' if len(candidates) == 1 else 'unresolved_or_multiple_forms',
            domain_compatibility='roster_only_pc_to_mobile_unvalidated'))
    weights = copilot / 'vision/onnx/identity.onnx'
    database = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
        version=VERSION, game='金铲铲之战', source_validation='community_index_not_official_attestation',
        actual_installed_game_patch='not_verified', heroes=heroes, board_class_mapping=mapping,
        board_model=dict(path=str(weights), sha256=sha256(weights) if weights.is_file() else None,
            meta=str(meta_path), meta_sha256=sha256(meta_path) if meta_path.is_file() else None,
            upstream=str(copilot), source='https://github.com/ZhongliangGuo/TFT-Copilot',
            license='PolyForm Noncommercial 1.0.0', status='experimental_pc_to_mobile_transfer',
            original_training_images_available=False, original_real_accuracy_independently_verified=False),
        sources=dict(manifest=str(MANIFEST), manifest_sha256=sha256(MANIFEST),
            index=str(source_index) if source_index else None,
            index_sha256=sha256(source_index) if source_index else None,
            class_names_sha256=sha256(foreign_path) if foreign_path.is_file() else None))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'hero_database.json', database)
    with sqlite3.connect(output / 'hero_database.sqlite3') as connection:
        connection.execute('CREATE TABLE IF NOT EXISTS heroes(uid TEXT PRIMARY KEY, hero_id TEXT, name TEXT, version TEXT, data_json TEXT)')
        connection.execute('DELETE FROM heroes')  # Only the newly generated database, never a source table.
        connection.executemany('INSERT INTO heroes VALUES(?,?,?,?,?)',
            [(x['uid'], x['hero_id'], x['name'], VERSION, json.dumps(x, ensure_ascii=False)) for x in heroes])
    write_json(output / 'catalog_summary.json', dict(records=len(heroes), unique_names=len({x['name'] for x in heroes}),
        resolved_board_classes=sum(x['usable'] for x in mapping), board_classes=len(mapping),
        index_verified=bool(index), downloaded_artwork=0, downloaded_weights=0))
    return database


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--source-index', type=Path)
    p.add_argument('--refresh-index', action='store_true', help='Bounded public metadata only; no artwork/model downloads')
    a = p.parse_args()
    index = refresh_index(a.output) if a.refresh_index else a.source_index
    db = build(a.output, index)
    print(json.dumps(dict(records=len(db['heroes']), output=str(a.output)), ensure_ascii=False))


if __name__ == '__main__':
    main()
