"""IPA as Chimera speaks it: normalising recognised phones to Chimera's inventory, and what each one
looks like on the face (visemes), so sounds can be swapped without the lips noticing.

Vowels: the face shows jaw opening (height) and lip rounding; tongue front/back is hidden.
Consonants: the face shows closed lips, lip-teeth, protruded lips, a tongue between the teeth; the rest
(tongue tip, body, uvula, glottis) is hidden.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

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


def free(p: str, rng: np.random.Generator, among: set[str] | None = None) -> str:
    """Any phone of the same kind (vowel or consonant, same sonority), whatever the lips do; `among`: only
    from these (a language's sounds)."""
    pool = among if among else INVENTORY
    if p in VOWELS:
        return str(rng.choice(sorted(v for v in pool if v in VOWELS)))
    son = CONSONANTS[p][1]
    opts = sorted(c for c in pool if c in CONSONANTS and CONSONANTS[c][1] == son)
    return str(rng.choice(opts or [c for c, (_, s) in CONSONANTS.items() if s == son]))


# how common each sound is across the world's languages (rough PHOIBLE-like shares): a language drawn with
# these weights has t, k, m, n, s, a, i, u more often than q, ħ, ʐ, ɤ, so it sounds like one people could speak
COMMON = {
    "p": .85, "b": .65, "m": .95, "t": .9, "d": .65, "k": .9, "g": .55, "n": .95, "s": .85, "z": .3, "ʃ": .4,
    "ʒ": .15, "tʃ": .4, "dʒ": .3, "f": .45, "v": .3, "l": .8, "r": .5, "ɾ": .4, "j": .85, "w": .75, "h": .6,
    "ʔ": .4, "ŋ": .55, "ɲ": .35, "x": .2, "ɣ": .15, "χ": .06, "ʁ": .15, "q": .06, "c": .1, "ɟ": .08, "ç": .05,
    "ʝ": .05, "θ": .1, "ð": .1, "ts": .2, "dz": .1, "ʂ": .05, "ʐ": .03, "tʂ": .05, "dʐ": .03, "ʈ": .1, "ɖ": .08,
    "ɬ": .05, "ɳ": .05, "ɭ": .03, "ʎ": .1, "ɫ": .1, "ʀ": .03, "ɰ": .03, "ɹ": .1, "ɻ": .02, "pf": .03, "ʋ": .1,
    "ɥ": .03, "ɕ": .05, "ʑ": .03, "tɕ": .05, "dʑ": .03,
    "a": .95, "i": .95, "u": .9, "e": .7, "o": .7, "ɛ": .4, "ɔ": .4, "ə": .4, "ɪ": .3, "ʊ": .25, "y": .1, "ø": .08,
    "œ": .05, "ɨ": .1, "ɯ": .08, "ɤ": .05, "ʌ": .1, "æ": .15, "ɐ": .1, "ɑ": .2, "ɒ": .08, "ɝ": .05,
}
CODAS = ("none", "sonorant", "any")


@dataclass
class Language:
    """A seeded sound system: which sounds it has (per lip shape), how they replace heard ones, and which
    clusters it allows (onset size, what may close a syllable)."""
    sounds: set[str]
    table: dict[str, str]  # every phone Chimera knows → one of `sounds`, same lip shape
    onset_max: int
    coda: str  # "none" | "sonorant" | "any"
    coda_max: int

    def describe(self) -> str:
        v = sum(p in VOWELS for p in self.sounds)
        cv = "C" * self.onset_max + "V" + ("" if self.coda == "none" else "C" * self.coda_max)
        return (f"{len(self.sounds) - v} consonants, {v} vowels, syllables {cv}"
                + (" (sonorant codas)" if self.coda == "sonorant" else ""))

    def sonorant_like(self, p: str) -> str | None:
        """A sonorant of the language that looks like `p` on the lips (for a syllable end), if it has one."""
        if p in VOWELS or CONSONANTS[p][1]:
            return p
        group = CONSONANTS[p][0]
        options = sorted(s for s in self.sounds if s in CONSONANTS and CONSONANTS[s] == (group, 1))
        return options[0] if options else None


def language(rng: np.random.Generator) -> Language:
    groups: dict[tuple, list[str]] = {}
    for p in INVENTORY:
        groups.setdefault(viseme(p), []).append(p)
    sounds: set[str] = set()
    for members in groups.values():  # every lip shape keeps at least one sound: lip sync holds
        w = np.array([COMMON.get(p, 0.05) for p in members]) ** 1.5
        k = max(1, int(round(len(members) * rng.uniform(0.25, 0.55))))
        sounds |= set(rng.choice(members, size=min(k, len(members)), replace=False, p=w / w.sum()).tolist())
    table = {}
    for members in groups.values():
        mine = sorted(p for p in members if p in sounds)
        perm = list(rng.permutation(mine))
        for p in members:  # each heard phone gets a fixed sound of the language, spread over them
            table[p] = perm[members.index(p) % len(perm)]
    return Language(sounds, table, onset_max=int(rng.choice([1, 1, 2, 2, 3])),
                    coda=str(rng.choice(CODAS, p=[0.35, 0.4, 0.25])), coda_max=int(rng.choice([1, 1, 2])))
