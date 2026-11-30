"""A contrast's stimulus and response modality and its stimulus material, from its record's tasks.

The corpus's modality and material authors (`legacy/add_modality.py`) read these. They come from the analysis's own
tasks in the record (Neurostore's `stimulus_modalities` and `response_modalities` features, and the tasks' stimuli
text); `add_modality.py` keeps the modalities it has authors for. Material is found in the stimuli text by keyword,
as the first release found it in the older records' task stimuli (`modality_cov.py`).
"""
from __future__ import annotations

import re
from typing import Any, Mapping

MATERIAL = {
    "verbal": r"\b(words?|letters?|sentences?|stor(y|ies)|texts?|pseudo-?words?|non-?words?|syllables?|nouns?|verbs?|"
              r"lexical|vocabulary|narratives?|passages?|phrases?)\b",
    "numeric": r"\b(digits?|numbers?|numerals?|arithmetic|integers?|sums?|equations?)\b",
    "faces": r"\b(faces?|facial|kdef|nimstim|radboud|ekman)\b",
    "pictures": r"\b(pictures?|photo(graph)?s?|images?|drawings?|objects?|scenes?|iaps|paintings?|cartoons?)\b",
    "spatial": r"\b(locations?|grids?|positions?|maze|routes?|maps?|spatial)\b",
    "body": r"\b(hands?|bod(y|ies)|limbs?|point-?light|action (videos?|clips?)|biological motion|gestures?)\b",
}
_MATERIAL = {k: re.compile(v, re.I) for k, v in MATERIAL.items()}


def contrast_modality(modality: Mapping[str, Any]) -> dict[str, list[str]]:
    """`{"material", "stimulus", "response"}` of an identities record's `modality` (`stimulus`, `response`, `stimuli`)"""
    text = " ".join(modality["stimuli"])
    return {"material": sorted(k for k, rx in _MATERIAL.items() if rx.search(text)),
            "stimulus": sorted(set(modality["stimulus"])), "response": sorted(set(modality["response"]))}
