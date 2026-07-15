#!/usr/bin/env python3
"""
imagenet_s_utils.py

Shared ImageNet-S (S50 / S300 / S919) dataset helpers used by path_analysis.py,
text_superclass_analysis.py and superclass_range_analysis.py:

  - build_classes(root)      : wnids + CLIP prompt names, derived from the
                                `validation/` directory listing + WordNet lemmas
                                (no per-split hardcoded class list, so S300/S919
                                work automatically once extracted).
  - build_superclasses(wnids): coarse WordNet-hypernym-derived grouping, used
                                as a stand-in for VOC's hand-curated
                                vehicle/animal/indoor/person hierarchy.
"""
import os
from nltk.corpus import wordnet as wn
from timm.data import ImageNetInfo

IMAGENET_S_ROOTS = {
    50:  '/workspace/hdd0/byeongcheol/ImageNetS50',
    300: '/workspace/hdd0/byeongcheol/ImageNetS300',
    919: '/workspace/hdd0/byeongcheol/ImageNetS919',
}


# ── Class list (from directory listing + WordNet lemma names) ─────────────────
def build_classes(root, include_background=True):
    """
    wnids  : synsets under <root>/validation, sorted — mask label (i+1) refers
             to wnids[i] (ImageNet-S encodes the rank of a synset within the
             sorted class list of its own split, not the global 1k index).
    classes: ['background', name_0, name_1, ...]  used as CLIP prompt nouns,
             or just [name_0, name_1, ...] if include_background=False.
    """
    val_dir = os.path.join(root, 'validation')
    wnids   = sorted(os.listdir(val_dir))
    info    = ImageNetInfo('imagenet-1k')
    names   = []
    for w in wnids:
        try:
            names.append(info.label_name_to_description(w).split(',')[0].strip())
        except KeyError:
            names.append(w)
    classes = ['background'] + names if include_background else names
    return wnids, classes


# ── Super-class grouping (WordNet hypernym closure) ────────────────────────────
# Priority-ordered anchor synsets, matched against each wnid's *full* hypernym
# ancestor closure (not just the first hypernym path — WordNet nouns can have
# multiple parents, e.g. 'wheeled_vehicle' is filed under both 'container.n.01'
# and 'vehicle.n.01', so path[0] alone misclassifies cars/trams/scooters).
_TIER1 = [
    ('animal',    'animal.n.01'),
    ('fungus',    'fungus.n.01'),
    ('food',      'food.n.01'),
    ('plant',     'plant_part.n.01'),
    ('vehicle',   'conveyance.n.03'),   # broader than vehicle.n.01: also covers trains
    ('furniture', 'furniture.n.01'),
    ('clothing',  'clothing.n.01'),
    ('clothing',  'covering.n.02'),     # footwear, umbrellas etc. — different WordNet branch
    ('container', 'container.n.01'),
]
_TIER2 = ('artifact_other', 'artifact.n.01')   # any man-made object not in _TIER1
_CANONICAL_ORDER = ['background', 'animal', 'vehicle', 'furniture', 'container',
                     'clothing', 'artifact_other', 'food', 'plant', 'fungus', 'other']


def _closure(synset):
    seen = set()
    def rec(node):
        if node.name() in seen:
            return
        seen.add(node.name())
        for h in node.hypernyms() + node.instance_hypernyms():
            rec(h)
    rec(synset)
    return seen


def _classify_wnid(wnid):
    synset = wn.synset_from_pos_and_offset(wnid[0], int(wnid[1:]))
    names  = _closure(synset)
    for label, anchor in _TIER1:
        if anchor in names:
            return label
    if _TIER2[1] in names:
        return _TIER2[0]
    return 'other'


def build_superclasses(wnids, include_background=True):
    """
    Returns:
      labels : superclass name per class in build_classes(root,
                include_background)'s class list (same length/order).
      present: the distinct superclass names actually used, in a fixed
                canonical order (for stable report/plot ordering).
    """
    labels = [_classify_wnid(w) for w in wnids]
    if include_background:
        labels = ['background'] + labels
    present = [c for c in _CANONICAL_ORDER if c in labels]
    return labels, present
