"""Offline material usage from 1.2 map components, without running the game."""
from collections import Counter, defaultdict
import struct

from audit_texture_groups import read_database
from prepare_sources import chunks, package_index


def _records(archive, variants):
    index = package_index(archive)
    with archive.open('rb') as stream:
        for variant in sorted(variants.keys() & index.keys()):
            offset, length = index[variant]
            stream.seek(offset)
            header = dict(chunks(stream.read(length)))
            yield variant, dict(chunks(header[1]))


def usage(game):
    """Trace possible appearances. Weights, occlusion and final seeds still matter."""
    db = read_database(game / 'game.db')
    tables = {k: v['records'] for k, v in db.items()}
    templates = {r['ID']: r for r in tables[4]}
    variants = {r['ID']: r['TemplateID'] for r in tables[5] if r['RndWeight'] > 0}
    parents = defaultdict(set)
    for r in tables[6]:
        if r['VariantID'] in variants:
            parents[r['TemplateLink']].add(variants[r['VariantID']])
    # Record one occurrence per material layer or terrain spot. A template
    # can select different textures depending on scene flags and RNG.
    placed = defaultdict(Counter)
    routes = defaultdict(Counter)
    for variant, data in _records(game / 'res' / 'Buildings.res', variants):
        for tag, route in ((2, 'wall'), (3, 'solid')):
            for _, fragment in chunks(data.get(tag, b'')):
                for slot, material in chunks(fragment):
                    if not (10 <= slot <= 17) or len(material) <= 2:
                        continue
                    for _, layer in chunks(dict(chunks(material))[2]):
                        values = dict(chunks(layer))
                        key = struct.unpack('<i', values[3])[0]
                        if key > 0:
                            placed[key][variants[variant]] += 1
                            routes[key][route] += 1
    spots = {r['ID']: r['MaterialID'] for r in tables[78]}
    for r in tables[50]:
        if r['PlacementID'] in variants and r['MaterialID'] in spots:
            key = spots[r['MaterialID']]
            placed[key][variants[r['PlacementID']]] += 1
            routes[key]['spot'] += 1
    by_id = defaultdict(Counter)
    ids = defaultdict(set)
    paths = defaultdict(Counter)
    bumps = defaultdict(set)
    for r in tables[9]:
        key = r['TemplateID']
        color = r['TextureID']
        if key in placed and r['RndWeight'] > 0 and r['BumpID']:
            bumps[color].add(r['BumpID'])
        if key in placed and key not in ids[color] and r['RndWeight'] > 0:
            ids[color].add(key)
            by_id[color].update(placed[key])
            paths[color].update(routes[key])
    tiles = {r['ID']: r for r in tables[14]}
    for variant, data in _records(game / 'res' / 'Terrain.res', variants):
        if 21 not in data:
            continue
        surface = dict(chunks(data[21]))
        grid = dict(chunks(surface[4]))
        for tile, count in Counter(grid[3]).items():
            if tile in tiles:
                row = tiles[tile]
                key = row['TextureID']
                by_id[key][variants[variant]] += count
                paths[key]['tile'] += count
                if row['BumpID']:
                    bumps[key].add(row['BumpID'])
    output = {}
    for key, counts in by_id.items():
        candidates = Counter()
        for scene, count in counts.items():
            seen = set()
            pending = [scene]
            while pending:
                node = pending.pop()
                if node in seen:
                    continue
                seen.add(node)
                if node in templates and min(templates[node]['Width'], templates[node]['Height']) >= 40:
                    candidates[node] += count
                pending.extend(parents[node] - seen)
        output[key] = dict(routes=dict(paths[key]), materials=sorted(ids[key]), bumps=sorted(bumps[key]),
                           scenes=[(n, templates[n]['UserName'], count)
                                   for n, count in candidates.most_common(10)])
    return output
