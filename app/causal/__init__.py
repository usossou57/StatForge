"""Méthodes d\'inférence causale (Phase 24).

Règle : toute méthode causale ajoute dans ``warnings`` les hypothèses
d\'identification qu\'elle exige et ne présente jamais son résultat comme une
preuve causale.
"""

from __future__ import annotations

from . import dag, did, gcomp, matching, mediation, propensity, rdd  # noqa: F401
