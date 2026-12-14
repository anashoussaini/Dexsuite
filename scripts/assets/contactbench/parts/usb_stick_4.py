"""USB stick 4 (``usb-stick-4``): the plug collides as exact convex pieces of the CAD, so it enters the USB slot with
its real 0.175 mm of play per side and its channel takes the slot's key.

The stick (CAD frame: plug along +x; plug x 6..18 mm on a flat bar (z -2.2..2.8 mm) with a key-ring loop; no
shoulder) has the kit's 12 x 5 mm plug tube with a hexagonal channel (its corners on the thick wall's side chamfered
at 45 deg, like the slot's key).  Genesis collides convex shapes and CoACD's pieces bulge 0.1-3 mm (IMPORT_REPORT).
Here (``mechanisms._insertion_geom.usb_shapes``, cached in ``collision.CACHE``):

* the tube, from the tip to where the channel or the plug ends: its walls as convex prisms of the CAD section (the
  thick and thin walls above and below the channel, and per side one piece per straight run of the channel's side),
  each within 0.02 mm of the CAD (``TOL_CONTACT``);
* the grip behind it: convex pieces within 0.25 mm (``TOL_BODY``), CoACD where a cross-section is not convex
  (a key-ring loop is cut at its mid-plane).
"""

from __future__ import annotations

from ..mechanisms._insertion_geom import usb_shapes


def collision(part):
    return usb_shapes(part)
