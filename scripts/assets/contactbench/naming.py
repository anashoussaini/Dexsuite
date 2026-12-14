"""Names of the ContactBench kit assets and variants in DexSuite.

Every kit asset gets a SLUG (its ContactBench key with ``-`` -> ``_``: ``doorknob-module`` -> ``doorknob_module``) and
every variant a TOKEN: a short lowercase code made of an AXIS LETTER and a VALUE, ``.`` written as ``p``.  A variant
of an asset is the tokens of its choices joined by ``-`` in the order of the asset's variant groups; an asset without
variants has the empty variant.  The same tokens form the variant part of the ContactBench environment names
(``docs/contactbench.md``), so a file name, an env name and a row of the docs table all read the same way:

    dexsuite/models/objects/contactbench/doorknob_module/s7p5-u72-handle2.xml
        s7p5     Rotation force               7.5 mm printed return spring
        u72      Amount of rotation to unlock 72 deg of knob/handle rotation retract the latch
        handle2  Door handle geometry         Handle 2

Axis letters (one per ContactBench variation axis, the website's names):

    f   Insertion force                f<indent mm>      the printed spring's indent (outlet, USB slot)
    s   Rotation force                 s<spring mm>      the printed return spring of the doorknob module
    u   Amount of rotation to unlock   u<deg>            doorknob module, lock module
    t   Amount of rotation to tighten  t<revolutions>    bottles, light bulbs and their slot
    d   Lightbulb geometry             d<diameter mm>    the bulb's diameter
    l   Screw / Bolt length            l<revolutions>    or ``llong`` for the long bolt
    grip tokens (Door handle / Doorknob geometry): handle1, handle2, knob1d50 ... knob2d60
    knob tokens (Knob geometry of the dials): flat, round

``token(variation, label)`` maps a catalog label to its token and ``parse(asset, tokens)`` maps back.  The table is
explicit on purpose: a new kit release with a new label fails loudly here instead of inventing a name.
"""

from __future__ import annotations

import re

# variation (as in catalog.json) -> (axis letter or "", {label: value})
_AXES: dict[str, tuple[str, dict[str, str]]] = {
    "Insertion force": ("f", {
        "0.2mm indent spring": "0p2", "0.4mm indent spring": "0p4", "0.6mm indent spring": "0p6",
        "0.7mm indent spring": "0p7", "0.85mm indent spring": "0p85", "1mm indent spring": "1"}),
    "Rotation force": ("s", {"5mm spring": "5", "7.5mm spring": "7p5", "10mm spring": "10"}),
    "Amount of rotation to unlock": ("u", {
        "40°": "40", "48°": "48", "60°": "60", "72°": "72", "80°": "80",
        "90°": "90", "180°": "180", "270°": "270", "360°": "360"}),
    "Amount of rotation to tighten": ("t", {
        "2 revolutions": "2", "2.5 revolutions": "2p5", "3 revolutions": "3", "3.5 revolutions": "3p5",
        "4 revolutions": "4"}),
    "Lightbulb geometry": ("d", {
        "45mm diameter": "45", "50mm diameter": "50", "55mm diameter": "55", "60mm diameter": "60",
        "65mm diameter": "65", "70mm diameter": "70", "80mm diameter": "80", "90mm diameter": "90"}),
    "Screw length": ("l", {"6.5 revolutions": "6p5", "7.5 revolutions": "7p5"}),
    "Bolt length": ("l", {"7 revolutions": "7", "8 revolutions": "8", "9 revolutions": "9", "Long": "long"}),
    "Door handle geometry": ("", {"Handle 1": "handle1", "Handle 2": "handle2"}),
    "Doorknob geometry": ("", {
        "Doorknob 1, 50mm diameter": "knob1d50", "Doorknob 1, 55mm diameter": "knob1d55",
        "Doorknob 1, 60mm diameter": "knob1d60", "Doorknob 2, 50mm diameter": "knob2d50",
        "Doorknob 2, 55mm diameter": "knob2d55", "Doorknob 2, 60mm diameter": "knob2d60"}),
    "Knob geometry": ("", {"Flat knob": "flat", "Round knob": "round"}),
}

TOKEN_RE = re.compile(r"^[a-z0-9]+$")


def asset_slug(key: str) -> str:
    return key.replace("-", "_")


def asset_key(slug: str) -> str:
    return slug.replace("_", "-")


def token(variation: str, label: str) -> str:
    if variation not in _AXES:
        raise KeyError(f"no axis for variation {variation!r}: add it to naming._AXES")
    letter, values = _AXES[variation]
    if label not in values:
        raise KeyError(f"no token for {label!r} of {variation!r}: add it to naming._AXES")
    return letter + values[label]


def label(variation: str, tok: str) -> str:
    letter, values = _AXES[variation]
    for lab, val in values.items():
        if letter + val == tok:
            return lab
    raise KeyError(f"{tok!r} is not a value of {variation!r}: one of {[letter + v for v in values.values()]}")


def axis_letter(variation: str) -> str:
    return _AXES[variation][0]


def variant_slug(groups, choice: dict[str, str | None]) -> str:
    """Tokens of ``choice`` ({variation: label or None}) in group order; None (an unused slot alternative) skipped."""
    toks = [token(g.variation, choice[g.variation]) for g in groups if choice.get(g.variation)]
    return "-".join(toks)


def parse(asset, slug: str) -> dict[str, str]:
    """{variation: label} of a variant slug of ``asset`` (a kit.Asset); groups not named take their default."""
    out: dict[str, str] = {}
    for tok in [t for t in slug.split("-") if t]:
        hits = []
        for g in asset.groups:
            try:
                hits.append((g, label(g.variation, tok)))
            except KeyError:
                continue
        if len(hits) != 1:
            raise KeyError(f"{asset.key}: token {tok!r} matches {len(hits)} variant groups")
        g, lab = hits[0]
        if g.variation in out:
            raise KeyError(f"{asset.key}: two tokens for {g.variation!r}")
        out[g.variation] = lab
    return out
