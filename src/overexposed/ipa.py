"""IPA as Chimera speaks it: normalising recognised phones to Chimera's inventory, and what each one
looks like on the face (visemes), so sounds can be swapped without the lips noticing.

Vowels: the face shows jaw opening (height) and lip rounding; tongue front/back is hidden.
Consonants: the face shows closed lips, lip-teeth, protruded lips, a tongue between the teeth; the rest
(tongue tip, body, uvula, glottis) is hidden.
"""

from __future__ import annotations

import unicodedata

import numpy as np

# vowel → (height 0 close .. 2 open, rounded)
VOWELS = {
    "i": (0, 0), "ɪ": (0, 0), "ɨ": (0, 0), "ɯ": (0, 0), "y": (0, 1), "u": (0, 1), "ʊ": (0, 1),
    "e": (1, 0), "ɛ": (1, 0), "ə": (1, 0), "ɤ": (1, 0), "ʌ": (1, 0), "ɝ": (1, 0),
    "ø": (1, 1), "œ": (1, 1), "o": (1, 1), "ɔ": (1, 1),
    "æ": (2, 0), "ɐ": (2, 0), "a": (2, 0), "ɑ": (2, 0), "ɒ": (2, 1),
}
# consonant → (viseme, sonorant)
CONSONANTS = {
    **{c: ("closed", 0) for c in ("p", "b")}, "m": ("closed", 1),
    **{c: ("labiodental", 0) for c in ("f", "v", "pf")}, "ʋ": ("labiodental", 1),
    **{c: ("protruded", 0) for c in ("ʃ", "ʒ", "tʃ", "dʒ", "ɕ", "ʑ", "tɕ", "dʑ")},
    **{c: ("protruded", 1) for c in ("w", "ɥ")},
    **{c: ("dental", 0) for c in ("θ", "ð")},
    **{c: ("hidden", 0) for c in ("t", "d", "k", "g", "c", "ɟ", "q", "s", "z", "ç", "ʝ", "x", "ɣ", "χ", "ʁ",
                                  "h", "ʔ", "ts", "dz", "ʂ", "ʐ", "tʂ", "dʐ", "ʈ", "ɖ", "ɬ")},
    **{c: ("hidden", 1) for c in ("n", "ŋ", "ɲ", "ɳ", "l", "ɫ", "ʎ", "ɭ", "r", "ɾ", "ʀ", "j", "ɰ", "ɹ", "ɻ")},
}
INVENTORY = {**{v: None for v in VOWELS}, **{c: None for c in CONSONANTS}}
_NEAR = {  # recognised phones Chimera has no target for → the nearest it has
    "ɡ": "g", "ɚ": "ɝ", "ɜ": "ə", "ɘ": "ə", "ɵ": "ø", "ʉ": "u", "ɶ": "œ", "ɞ": "ɔ", "ʏ": "y",
    "ʍ": "w", "ɺ": "l", "ʟ": "ɫ", "ɧ": "ʃ", "ɸ": "f", "β": "v", "ʙ": "b", "ɢ": "g", "ɴ": "ŋ", "ɱ": "m",
    "ħ": "h", "ʕ": "ʁ", "ɦ": "h", "ɽ": "ɾ", "ʡ": "ʔ", "ʃʲ": "ʃ", "ɤ̞": "ɤ", "ɯ̽": "ɯ",
}
_MODIFIERS = set("ʰʲʷˠˤːˑ˞ʼⁿˡ̃")


def is_vowel(p: str) -> bool:
    return p in VOWELS


def normalize(phone: str) -> tuple[list[str], bool]:
    """A recognised phone → Chimera phones (a diphthong splits into its vowels) and whether it was nasal."""
    phone = unicodedata.normalize("NFC", phone.strip())
    if phone in INVENTORY:
        return [phone], False
    if phone in _NEAR:
        return [_NEAR[phone]], False
    decomposed = unicodedata.normalize("NFD", phone)
    nasal = "̃" in decomposed
    bare = "".join(ch for ch in decomposed if not unicodedata.combining(ch) and ch not in _MODIFIERS)
    bare = unicodedata.normalize("NFC", bare)
    if bare in INVENTORY:
        return [bare], nasal
    if bare in _NEAR:
        return [_NEAR[bare]], nasal
    out = []
    for ch in bare:  # a sequence: diphthongs (uə, aɪ), affricate spellings
        ch = _NEAR.get(ch, ch)
        if ch in INVENTORY:
            out.append(ch)
    return out, nasal


def viseme(p: str) -> tuple:
    return ("v", *VOWELS[p]) if p in VOWELS else ("c", *CONSONANTS[p])


def cipher(rng: np.random.Generator) -> dict[str, str]:
    """A seeded sound-change table: every phone → another that looks the same on the face (same viseme,
    same sonority). Fixed per seed, so a word always becomes the same alien word: it sounds like a language."""
    groups: dict[tuple, list[str]] = {}
    for p in INVENTORY:
        groups.setdefault(viseme(p), []).append(p)
    table = {}
    for members in groups.values():
        perm = list(rng.permutation(members))
        if len(members) > 1:  # a derangement: nothing maps to itself
            while any(a == b for a, b in zip(members, perm)):
                perm = list(rng.permutation(members))
        table.update(zip(members, perm))
    return table


def free(p: str, rng: np.random.Generator) -> str:
    """Any phone of the same kind (vowel or consonant, same sonority), whatever the lips do."""
    if p in VOWELS:
        return str(rng.choice(list(VOWELS)))
    son = CONSONANTS[p][1]
    return str(rng.choice([c for c, (_, s) in CONSONANTS.items() if s == son]))
