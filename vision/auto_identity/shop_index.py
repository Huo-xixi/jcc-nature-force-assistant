"""Local SIFT retrieval: automatically labeled artwork, geometric verification."""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from .catalog import OUTPUT, read
from vision.piece_pipeline.common import sha256, write_json


def build_index(database=OUTPUT / 'hero_database.json', output=None):
    database = Path(database)
    output = Path(output or database.parent / 'shop_features.npz')
    db = read(database)
    sift = cv2.SIFT_create(nfeatures=450, contrastThreshold=.025)
    arrays = {}
    for row in db['heroes']:
        if sha256(row['reference_image']) != row['image_sha256']:
            raise ValueError('Artwork hash changed')
        with Image.open(row['reference_image']) as im:
            im = im.convert('RGB')
            im = im.resize((640, round(im.height * 640 / im.width)))
            gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
        points, descriptors = sift.detectAndCompute(gray, None)
        arrays['points_' + row['hero_id']] = np.array([p.pt for p in points], np.float32).reshape(-1, 2)
        arrays['features_' + row['hero_id']] = descriptors if descriptors is not None else np.empty((0, 128), np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    write_json(output.with_suffix('.json'), dict(database_sha256=sha256(database), feature_file_sha256=sha256(output),
        labels_from='versioned_resource_id_metadata', algorithm='SIFT450_ratio0.70_RANSAC5px',
        real_game_accuracy=None, contains_model_pseudolabels=False, version=db['version']))
    return output


@lru_cache(maxsize=4)
def _load(path, modified):
    del modified
    metadata = read(Path(path).with_suffix('.json'))
    if sha256(path) != metadata['feature_file_sha256']:
        raise ValueError('Shop feature file changed')
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def match_artwork(artwork, db, index_path=OUTPUT / 'shop_features.npz'):
    index_path = Path(index_path)
    features = _load(str(index_path), index_path.stat().st_mtime_ns)
    image = artwork.convert('RGB').resize((438, 282))
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    mask = np.zeros(gray.shape, np.uint8)
    mask[:250, 160:] = 255  # Ignore trait badges on the left and footer at the bottom.
    points, descriptors = cv2.SIFT_create(nfeatures=450, contrastThreshold=.025).detectAndCompute(gray, mask)
    if descriptors is None or len(points) < 8:
        return dict(accepted=False, hero_id=None, hero_name='unknown', reason='insufficient_visual_features',
                    inliers=0, score=0., score_semantics='geometric_support_not_correctness_probability')
    ranked = []
    matcher = cv2.BFMatcher()
    for hero in db['heroes']:
        target = features['features_' + hero['hero_id']]
        if len(target) < 2:
            continue
        pairs = matcher.knnMatch(descriptors, target, k=2)
        good = [m for m, n in pairs if m.distance < .70 * n.distance]
        inliers, ratio, coverage = 0, 0., 0.
        if len(good) >= 4:
            source = np.float32([points[m.queryIdx].pt for m in good])
            dest = features['points_' + hero['hero_id']][[m.trainIdx for m in good]]
            transform, selected = cv2.findHomography(source, dest, cv2.RANSAC, 5)
            if transform is not None and selected is not None and np.isfinite(transform).all():
                chosen = source[selected.ravel().astype(bool)]
                # Count distinct matches. Repeated descriptors at one location cannot establish identity.
                inliers = len(np.unique(np.rint(chosen), axis=0))
                ratio = inliers / len(good)
                if len(chosen) >= 4:
                    coverage = float(cv2.contourArea(cv2.convexHull(chosen))) / (438 * 282)
        ranked.append(dict(hero_id=hero['hero_id'], hero_name=hero['name'], inliers=inliers,
                           ratio=ratio, coverage=coverage, matches=len(good)))
    ranked.sort(key=lambda r: (r['inliers'], r['ratio']), reverse=True)
    best, runner = ranked[:2]
    accepted = (best['inliers'] >= 8 and best['ratio'] >= .45 and best['coverage'] >= .025
                and best['inliers'] - runner['inliers'] >= 4
                and best['inliers'] >= 1.8 * max(1, runner['inliers']))
    return dict(accepted=accepted, hero_id=best['hero_id'] if accepted else None,
        hero_name=best['hero_name'] if accepted else 'unknown', reason='geometric_match' if accepted else 'weak_or_ambiguous_geometry',
        inliers=best['inliers'], inlier_ratio=best['ratio'], coverage=best['coverage'],
        score=min(1., best['inliers'] / 30.) * best['ratio'],
        score_semantics='geometric_support_not_correctness_probability', top3=ranked[:3])


if __name__ == '__main__':
    print(build_index())
