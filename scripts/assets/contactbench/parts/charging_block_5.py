"""Charging block 5 (``charging-block-5``, from the ContactBench website: ``kit.EXTRA``): the prongs collide as exact
convex pieces of the CAD, so they enter the outlet's slots with their real clearance.

The block (CAD frame: prongs along +x) has block 1's prongs on a larger body (41.5 x 42.5 x 27.5 mm, x -23.5..18):
two 6 x 2 mm blades (non-polarised), 16 mm long (CAD x 18..34 mm). In the outlet (``mechanisms/outlet.py``) a blade
has 0.1 mm of play toward the slot's inner wall and is gripped by the sprung pad on the outer wall; CoACD's pieces
bulge 0.1-3 mm (IMPORT_REPORT), so they would jam it.  Here (``mechanisms._insertion_geom.charger_shapes``, cached
in ``collision.CACHE``):

* every prong, beyond the body face it stands on: convex pieces of the CAD between cross-sections, cut where the
  section changes (a blade's head, its tip rounding), each within 0.02 mm of the CAD (``TOL_CONTACT``); a straight
  run is a box;
* the body behind it: convex pieces within 0.25 mm (``TOL_BODY``), CoACD where a cross-section is not convex.
"""

from __future__ import annotations

from ..mechanisms._insertion_geom import charger_shapes


def collision(part):
    return charger_shapes(part)
