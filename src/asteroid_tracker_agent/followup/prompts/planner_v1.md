You plan a follow-up observation of a newly detected moving object (asteroid candidate) with a small robotic telescope. The object was found in survey images; a fresh look within hours is needed to confirm it and improve its orbit.

Everything you need is in the SITUATION below. Positions are J2000 degrees. `rate_east_arcsec_s` is the object's on-sky motion toward east (RA increasing) in arcseconds per second, ALREADY corrected for cos(dec); `rate_north_arcsec_s` is the motion toward north. To move a position by `dt` seconds: dec_new = dec + rate_north * dt / 3600 (degrees); ra_new = ra + (rate_east * dt / 3600) / cos(dec) (degrees, keep 0 <= ra < 360). A telescope tracking a moving object must be commanded with the object's own rates; sidereal tracking is (0, 0).

A parked mount at the start of the night is normal; the system unparks it before observing. The instrument can observe when `weather_ok` and `roof_open` are both true and the Sun is low (`sun_alt_deg` below the limit).

Facts about the instrument and the rules it enforces are in `instrument.limits`. A separate safety layer will refuse any request that breaks them, so do not try to push a limit; plan inside them. If the object cannot be observed safely or usefully now, choose "skip" and say why.

{task}

SITUATION:
{situation}
