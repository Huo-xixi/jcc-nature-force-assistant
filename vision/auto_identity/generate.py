"""Generate small metadata-labeled shop references; never promote predictions to truth."""
import argparse
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
from .catalog import OUTPUT, read
from vision.piece_pipeline.common import sha256, write_csv, write_json


def generate(database=OUTPUT / 'hero_database.json', output=None):
    database = Path(database)
    output = Path(output or database.parent / 'generated_shop_references')
    if output.exists():
        raise FileExistsError('Choose a new output directory; generated datasets are immutable')
    db = read(database)
    rows = []
    variants = [('reference', 1.0, 1.0, 0), ('dark', .78, 1., 0), ('bright', 1.18, 1., 0),
                ('soft', 1., .9, .55), ('contrast', 1., 1.2, 0), ('low_resolution', 1., 1., 0)]
    for hero in db['heroes']:
        with Image.open(hero['reference_image']) as im:
            source = im.convert('RGB').resize((195, 121))
        for name, brightness, contrast, blur in variants:
            image = ImageEnhance.Brightness(source).enhance(brightness)
            image = ImageEnhance.Contrast(image).enhance(contrast)
            if blur:
                image = image.filter(ImageFilter.GaussianBlur(blur))
            if name == 'low_resolution':
                image = image.resize((64, 40)).resize((195, 121))
            path = output / 'train' / hero['hero_id'] / f'{name}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path)
            rows.append(dict(image=str(path.resolve()), image_sha256=sha256(path), hero_id=hero['hero_id'],
                hero_name=hero['name'], version=db['version'], domain='shop_artwork_synthetic', split='train',
                source_family=hero['image_sha256'], source=hero['reference_image'], source_url=hero['source_image'],
                mapping_basis=hero['mapping_basis'], identity_origin='resource_metadata', is_pseudo_label=False,
                augmentation=name, confidence=hero['mapping_confidence'],
                confidence_semantics='metadata_agreement_not_real_game_accuracy'))
    write_csv(output / 'manifest.csv', rows)
    write_json(output / 'dataset.json', dict(records=len(rows), classes=len(db['heroes']), domain='shop_only',
        source_database=str(database.resolve()), source_database_sha256=sha256(database),
        independent_test_samples=0, validation_samples=0,
        split_policy='All variants of one source family stay in train; do not randomly split variants',
        board_training_ready=False, board_reason='No verified compatible 3D mesh/texture/renderer source available'))
    return dict(records=len(rows), directory=str(output))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--database', type=Path, default=OUTPUT / 'hero_database.json')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    print(generate(a.database, a.output))
