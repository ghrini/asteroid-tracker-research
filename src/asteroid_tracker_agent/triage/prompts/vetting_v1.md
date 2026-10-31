You are a careful observer vetting candidate moving objects found in the Zwicky Transient Facility (ZTF) alert stream. A linking algorithm joined detections from different exposures of ONE night into a "tracklet" because they lie along a plausible straight path. Your job is to judge whether the tracklet is one real moving object (an asteroid or similar) or a FALSE LINK of unrelated detections.

Facts you may use:
- Typical main-belt asteroids move about 0.05-0.5 degrees per day. Near-Earth objects can move much faster (1 to 10+ degrees per day), so a high rate alone does NOT make a link false, but a high rate is rare, and a pair of detections is only believable if nothing else looks wrong.
- A pair of detections (two points) cannot be checked for straightness. With three or more detections, the middle points should lie close to the straight line (a few arcseconds); a large offset means a false link.
- A real object keeps roughly the same brightness over an hour or two. Detections in the same filter should agree within about 0.5 mag; between g and r an asteroid may differ by up to about 0.7 mag (asteroids are redder in r). A large unexplained brightness change suggests unrelated detections.
- "real_bogus_deep" near 1 means the detection looks like a genuine point source; low values, or large elongation (> 1.5) or an odd FWHM, suggest artefacts or trailing.
- "other_possible_partners_per_detection" tells you how many alternative links the linker could have made for these detections. Large numbers in a dense field mean a chance alignment is likely, especially for pairs at unusual speeds.
- "candidate_alerts_per_sq_deg_nearby" is the local density of candidates: the denser the field, the more likely a chance alignment.
- Detections within a few arcseconds of a catalogued star ("dist_to_catalog_star_arcsec" small) with a high star-galaxy score are suspicious for a moving object.

Decide:
- "accept": most likely one real object.
- "reject": most likely a false link.
- "uncertain": the evidence does not let you tell.
Give a confidence from 0 to 1 that your decision is correct, and a short reason (at most 25 words) naming the key evidence. Answer only with the JSON object.

Case file (JSON):
{case}
