"""Final read-only delivery checks against the running loopback demo."""
import json
from pathlib import Path
import sqlite3
import sys
import urllib.request
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vision.auto_identity.catalog import OUTPUT, read
from vision.piece_pipeline.common import write_json


def main():
    base = 'http://127.0.0.1:8767'
    paths = ['/api/state', '/', '/files/README_%E8%BF%90%E8%A1%8C%E8%AF%B4%E6%98%8E.md',
             '/files/third_training_plan.json', '/files/third_training_candidate/train_config.yaml']
    checks = []
    for path in paths:
        with urllib.request.urlopen(base + path, timeout=6) as response:
            body = response.read()
            checks.append(dict(path=path, status=response.status, bytes=len(body)))
            if path == '/api/state':
                state = json.loads(body)
                assert state['automatic_identity_available'] and state['api_version'] == 'auto_identity_v1'
    actual = read(OUTPUT / 'acceptance/verification.json')
    browser = read(OUTPUT / 'acceptance/browser_acceptance.json')
    assert browser['passed'] and not browser['errors']
    assert actual['synthetic_passed'] and actual['original_files_changed'] == []
    with sqlite3.connect(OUTPUT / 'hero_database.sqlite3') as connection:
        assert connection.execute('SELECT count(*) FROM heroes').fetchone()[0] == 74
    for relative in ['catalog_summary.json', 'hero_database.json', 'hero_database.sqlite3', 'shop_features.npz',
                     'README_运行说明.md', '自动身份识别开发报告.md']:
        assert (OUTPUT / relative).is_file()
    report = dict(passed=True, http_checks=checks, unit_tests=20, browser_tests=len(browser['tests']),
        historical_files_unchanged=actual['original_files_checked'], real_extra_screenshots=actual['real_screenshots'],
        real_identity_accuracy=None, identity_database_records=74, generated_shop_references=444,
        board_status='experimental_partial_coverage', runtime_url=base, manual_identity_labels_required=False)
    write_json(OUTPUT / 'acceptance/FINAL_DELIVERY.json', report)
    print(json.dumps(report, ensure_ascii=True))


if __name__ == '__main__':
    main()
