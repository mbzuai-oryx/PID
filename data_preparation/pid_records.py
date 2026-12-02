"""Shared code of the data preparation scripts: one PID training episode per query.

An episode holds the three supervision routes of one image and one query:
``direct`` (the direct-box answer used by the baselines), ``round1`` (reference to
point addresses) and ``round2`` (point address to one box). Coordinates are
integers in [0, 1000], normalized to the image.
"""
import hashlib
import json

SCHEMA = "caw-pivr-unified-hbb-episode-v2"


def identity(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:24]


def geometry(values):
    return "<box>" + ("None" if values is None else "".join(f"<{v}>" for v in values)) + "</box>"


def normalize_box(box, width, height):
    """Pixel [x1, y1, x2, y2] -> integers in [0, 1000]; a box keeps at least one unit per side."""
    x1, y1, x2, y2 = (min(1000, max(0, round(1000 * v / s))) for v, s in zip(box, (width, height, width, height)))
    if x2 <= x1:
        x1, x2 = (x1, x1 + 1) if x1 < 1000 else (999, 1000)
    if y2 <= y1:
        y1, y2 = (y1, y1 + 1) if y1 < 1000 else (999, 1000)
    return [x1, y1, x2, y2]


def inside(point, box):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def unique_points(boxes, seed):
    """One address per box. Addresses of one reference never coincide; None if that is impossible."""
    centers = [(round((b[0] + b[2]) / 2), round((b[1] + b[3]) / 2)) for b in boxes]
    if len(set(centers)) != len(centers):
        return None
    result, used = [], set()
    for n, box in enumerate(boxes):
        h = hashlib.sha256(f"{seed}|{n}".encode()).digest()
        radius = (0.0, 0.25, 0.5, 0.75)[h[0] % 4]
        directions = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
        forbidden = used | (set(centers) - {centers[n]})
        candidates = []
        for r in [radius] + [v for v in (0.25, 0.5, 0.75, 0.0) if v != radius]:
            for offset in range(8):
                dx, dy = directions[(h[1] + offset) % 8]
                candidates.append((round((box[0] + box[2]) / 2 + dx * r * (box[2] - box[0]) / 2),
                                   round((box[1] + box[3]) / 2 + dy * r * (box[3] - box[1]) / 2)))
        point = next((p for p in candidates if p not in forbidden), None)
        if point is None:
            return None
        result.append(list(point))
        used.add(point)
    return result


def negative_addresses(groups, eid, count):
    """Addresses with no box: centres of other references' boxes first, then random points."""
    chosen, seen = [], set()

    def add(reference, point, boxes, kind):
        key = (reference, *point)
        if key in seen or any(inside(point, box) for box in boxes):
            return
        seen.add(key)
        chosen.append(dict(branch_id=eid + ":null:" + identity(*key), reference=reference, point=list(point),
                           target_hbb=None, polarity="negative", negative_type=kind))

    for reference, boxes in groups:
        for other, other_boxes in groups:
            if other != reference:
                for b in other_boxes:
                    add(reference, [round((b[0] + b[2]) / 2), round((b[1] + b[3]) / 2)], boxes, "wrong_class")
    for attempt in range(max(256, count * 32)):
        if len(chosen) >= count:
            break
        h = hashlib.sha256(f"{eid}|negative|{attempt}".encode()).digest()
        reference, boxes = groups[attempt % len(groups)]
        point = [int.from_bytes(h[:2], "big") % 1001, int.from_bytes(h[2:4], "big") % 1001]
        add(reference, point, boxes, "background" if boxes else "class_absent")
    return chosen[:count]


def episode(task, dataset, stage, image, size, groups, key):
    """Build one episode. ``groups`` is a list of (reference, boxes); an empty list of
    boxes marks a queried reference that is absent from the image. Returns None when
    two boxes of one reference share a centre, because their addresses would coincide."""
    groups = [(reference, sorted(boxes)) for reference, boxes in groups]
    eid = "pid_" + identity(dataset, stage, image, key)
    total = sum(len(boxes) for _, boxes in groups)
    if task == "detection":
        question = ("Locate all the instances that matches the following description: "
                    + "</c>".join(reference for reference, _ in groups) + ".")
    else:
        question = f"Locate a single instance that matches the following description: {groups[0][0]}."
    answer = "".join(f"<ref>{reference}</ref>" + ("".join(map(geometry, boxes)) if boxes else geometry(None))
                     for reference, boxes in groups)
    round1, round2, targets = [], [], []
    for reference, boxes in groups:
        points = [[round((b[0] + b[2]) / 2), round((b[1] + b[3]) / 2)] for b in boxes]
        addresses = unique_points(boxes, eid + reference)
        if addresses is None:
            return None
        prompt = (f"Point to all instances that match the following categories: {reference}."
                  if task == "detection" else f"Point to: {reference}.")
        round1.append(dict(
            branch_id=eid + ":r1:" + identity(reference), reference=reference,
            polarity="positive" if boxes else "negative", target_points=points,
            conversations=[
                {"from": "human", "value": "<image>\n" + prompt},
                {"from": "gpt", "value": f"<ref>{reference}</ref>"
                 + ("".join(map(geometry, points)) if points else geometry(None))}]))
        instances = []
        for i, (box, point, address) in enumerate(zip(boxes, points, addresses)):
            bid = eid + ":r2:" + identity(reference, i)
            round2.append(dict(branch_id=bid, reference=reference, point=address, target_hbb=box, polarity="positive"))
            instances.append(dict(branch_id=bid, point_global=point, geometry_global=box))
        targets.append(dict(reference=reference, instances=instances))
    # About one address in ten has no box; an episode without targets keeps one.
    round2.extend(negative_addresses(groups, eid, max(round(total / 9), 0 if total else 1)))
    return dict(
        schema_version=SCHEMA, episode_id=eid, stage=stage, task=task, dataset=dataset, image=image,
        image_size=list(size),
        direct=dict(conversations=[{"from": "human", "value": "<image>\n" + question},
                                   {"from": "gpt", "value": answer}], target_count=total),
        round1=dict(branches=round1), round2=dict(branches=round2), target_groups=targets)


class Writer:
    """Append episodes to a JSONL file and count what was written."""

    def __init__(self, path, append):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not append:
            raise SystemExit(f"{path} exists; pass --append to add to it")
        self.path, self.handle = path, path.open("a" if append else "w")
        self.episodes = self.targets = self.skipped = 0

    def write(self, row):
        if row is None:
            self.skipped += 1
            return
        self.handle.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")
        self.episodes += 1
        self.targets += row["direct"]["target_count"]

    def close(self):
        self.handle.close()
        print(f"{self.path}: wrote {self.episodes:,} episodes with {self.targets:,} targets; "
              f"skipped {self.skipped:,} with coinciding box centres")
