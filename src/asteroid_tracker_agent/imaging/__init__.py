"""From telescope pictures to asteroid measurements (no LLM).

frames       a picture plus what the camera recorded (start time, exposure, rough pointing); FITS I/O
projection   gnomonic (tangent-plane) projection between sky and standard coordinates
synth        synthetic picture sequences with known answers (stars, movers, noise, hot pixels, cosmic rays)
detect       background, source detection, centroids, junk rejection
astrometry   plate solution: match detections to a reference catalogue, fit pixel -> sky
movers       remove everything stationary, link straight-line movers across pictures
pipeline     run the whole chain on a sequence; write measurement rows (CSV and ADES)

Status: tested on synthetic pictures only. Real pictures need a reference star catalogue for the field
(for example Gaia DR3) and, for a camera without a header pointing, a blind plate solver (for example
ASTAP or astrometry.net) to provide the starting guess.
"""
