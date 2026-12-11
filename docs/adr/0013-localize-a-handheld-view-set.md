# Localize a hand-held view set against the rig's IR940 mesh

**Status: proposed, unvalidated.** Nothing below has been measured on hand-held
data. The design is settled to the point where a feasibility spike (Phase 1) can
decide it, and that spike's pass/fail criteria are fixed here *before* it runs so
the result cannot be read to fit. Every number quoted is either from
[ADR 0011](./0011-localize-by-rendering-the-mesh.md) or derived from one of its
numbers, and says so.

Builds on [ADR 0011](./0011-localize-by-rendering-the-mesh.md) and
[ADR 0002](./0002-calibrate-new-camera-for-retexture.md); changes neither. The
emitted calibrations are the same one-view scenes `pgs-retexture --calibration`
already consumes, so [ADR 0012](./0012-depth-test-the-projective-texture.md)'s
projective texture applies to each view unchanged.

## Context

`pgs-localize` puts **one** camera into a solved scene: one query image, a prior
pose, a K that is either supplied or fitted by DLT from that one image, and a
standoff gate that is a constant of one rig. That fits the overhead camera. We
now need the same thing for a **hand-held view set**: many IR images of one
plate, from one camera held by hand, to be textured onto the mesh one view at a
time.

What is known about that data, and what each fact rules out:

| fact | consequence |
|---|---|
| Hand-held IR, ~980 nm; the mesh's main texture is RGB | Render-and-match against the mesh as normally textured is cross-band, which ADR 0011 never measured. Its local normalization absorbs *processing* differences, not band differences. |
| No pose metadata; poses irregular | No generic prior (ADR 0011 used one). The sparse backend is cross-band too, so not a dependable prior source either. |
| One camera, K unknown, focus fixed | One K exists and is shared by every view, so it can be solved once. But ADR 0011's degeneracy applies: near-fronto-parallel, a wrong focal is absorbed into standoff. |
| Angle and distance held roughly constant, by hand | Varied distance cannot be relied on to make focal observable; *tilt* variation, which a hand never removes entirely, may. |
| Noticeable lens distortion toward the edges | Pinhole is not an option; `pinhole_radial_k3` from the start. |
| Overlap between views variable, sometimes too thin to match | The set may fall into several disconnected groups and some singletons. Nothing may *require* view-to-view matches. |
| No standoff is fixed | The standoff gate, the one correspondence-independent check in ADR 0011, has no counterpart. |
| The rig scan carries an IR940 capture | A near-band texture from the same session and solve as the mesh, with the rig's coverage. See Decision 2. |
| A spectral set of the same plate, with the same bands as ADR 0011's, **is** registered to the scan | A whole-plate view at a known pose, in 940 nm: the source of the prior. See Decision 2. |
| Spectral and 3D captures: one session. Hand-held: a different one. No record of handling in between. | **Assumed:** no fragment moved between sessions. The plate is then in the arrangement the mesh describes, up to a rigid motion the poses absorb. See Decision 5 for what still checks it. |
| Lighting handled differently in the two sessions, details unknown | Shading on relief may differ even in the same band. |
| No glass in any session | No reflection or refraction terms. |
| Hand-held footprint on the plate unknown | Measured in Phase 1 rather than assumed. |

## Decision

### 1. Camera calibration, not image registration

Each hand-held view gets a pose and an intrinsic in the mesh's frame, not a 2D
warp onto a reference image. A homography is exact only for a plane: relief of
height *h* under a tilt difference *θ* between two views leaves roughly
*h*·tan *θ* of parallax, which at close-up resolution is many pixels, and a
warp cannot see occlusion or reach a surface the reference view did not image.
Calibration is also the shape every existing consumer takes.

Image-to-image matching appears inside the method -- the similarity RANSAC
(ADR 0011 §5) and the view-to-view tie points -- but only to find
correspondences. Its output is never the result.

### 2. Anchor to the rig's IR940 mesh; take the prior from the overhead view

A hand-held view needs two things from outside its own set: a texture it can be
matched against in its own band, and a starting pose. They come from different
sources.

1. **The IR reference mesh is the rig's IR940 capture**, applied by **capture
   retexture** (`pgs-retexture --capture`, ADR 0001) -- the kind of mesh ADR 0011
   was validated against. Three things make it the right anchor:
   - *Band.* 940 nm against the hand-held's ~980 nm is a 40 nm gap. ADR 0011
     already measured a wider one: its control matched spectral 940 against
     spectral 1050 -- 110 nm apart -- at **0.345 px**. That control held camera,
     capture and lighting fixed, so it isolates band and says nothing about
     lighting (see Phase 1), but it makes the band gap the smaller risk by a
     distance.
   - *Coverage.* Every rig camera contributes, so the texture covers what the rig
     saw rather than what one viewpoint saw.
   - *No intermediate registration.* The texture comes from the same solve as the
     geometry, so render-and-match anchors each hand-held view to the mesh
     directly.
2. **The prior comes from the overhead spectral view.** Its 940 nm image covers
   the whole plate at a pose ADR 0011 already solved. A hand-held view, resampled
   to the overhead's pixel scale, is matched against that image -- 2D↔2D, near
   band, the similarity RANSAC absorbing scale and in-plane rotation -- and the
   matches are lifted through the mesh's **position map rendered once from the
   overhead pose**. That is a resection with no prior, and it seeds
   render-and-match against the IR reference mesh from the hand-held's own pose:
   ADR 0011's chained mode, with the overhead view in the place of the sparse
   backend. The overhead pose only has to land the hand-held view inside
   render-and-match's basin -- ADR 0011 measured convergence from **861 px** off
   -- so its error does not reach the emitted pose.

What this leaves:

- **The accuracy floor is the reconstruction's.** ADR 0011 attributes ~1.9 px of
  its ~2 px floor to the mesh and its texture. That floor carries over in kind;
  its size for a shorter-focal, closer camera is not measured. It is not
  inherited from the overhead registration, and nothing correlates it across
  views through one shared solve.
- **Coverage gaps remain, smaller.** Faces no rig camera saw take an empty color
  in the atlas; faces with no UVs render with a position but no color
  (`localize_render.cpp`). Either way the render has a boundary no photograph
  shows. The render therefore needs a **texture-validity mask**, covering both,
  handed to feature detection so no keypoint is taken from it. The atlas is built
  with an empty color chosen so that it can be told from dark surface.
- **The resolution gap is the atlas's.** Render-and-match runs at roughly the
  IR940 atlas's texel scale, so detail finer than that reaches the solve only
  through view-to-view tie points. The overhead's coarser scale (~70 µm/px,
  derived from ADR 0011's control: 0.345 px = 24 µm) limits only the prior.
- **Frames.** Capture retexture textures the mesh's own geometry, so the IR
  reference mesh is in the mesh's frame by construction. The overhead
  calibration is not: it must be in the same frame, centered or not, and ADR 0011
  §2 showed a frame error is invisible to every residual.

**Fallbacks, chosen knowingly rather than built first.** A plate with no rig
IR940 capture can texture the mesh from the overhead 940 band instead
(`pgs-retexture --calibration`). The hand-held views then inherit the overhead
registration: a floor of ~0.15 mm (1.81–2.53 px held-out at ~70 µm/px), the same
bias in every view, and one viewpoint's coverage. A plate with no registered
overhead view needs a manual seed per group. The tool names which path it took.

*Amended: a virtual overhead instead of a manual seed.* The prior needs only an
image of the plate whose pixels have known world positions, and a render of the
IR reference mesh from straight above is one. `--virtual-overhead` writes that
camera from the mesh's bounding box and renders it in the same pass as its
position map (`position-map --output-image`). CR04, which has no registered
overhead, localized all three of its views through it. It costs one check: the
overhead QA comparison would only compare the reference with itself, so it is
not run, and the hand-held pairs are the only graded evidence. The manual seed
remains unbuilt; a plate with neither an overhead nor a reference mesh is still
refused.

*Amended after PHerc118 Cr04 band 0950-40-b: a neighbor's pose when the
overhead gives none.* Seven of 35 views found no prior. Five were at the edge
of the grid or blank: x05y01 and x05y02 had no features at all, even to
OpenMVG's SIFT. x04y02 was in the interior and left a hole in the combined
texture. Its 5.5k features, against 13-36k for most views, gave 4-5 consistent
matches against the overhead at every scale, too few to resect. It still had a
surviving pair with five neighbors: Decision 3's matching placed it in the
group, but nothing in the run could use that, because a view with no pose was
in none of the group's ties.

So `view --prior-calibration` takes the prior from one or more given poses
instead of the overhead. The mesh is rendered at each pose with the view's
starting K, the query is matched against each render as it would be against
the overhead, and the resection that keeps the most inliers is the prior.
Refinement then goes on as usual, so what is emitted is an ordinary
mesh-anchored calibration, and the view enters the groups, the adjustment and
QA like any other. A pose only has to overlap the view; it does not have to
fall inside render-and-match's basin. `pgs-localize-set` passes it the
mesh-only calibrations of every localized view the failed view shares a
surviving pair with. It retries only views whose report says `no-prior`,
because any other failure would fail the same way from a neighbor's pose. It
repeats while views are being placed, so a view whose only neighbors were
placed this way is reached too. Such a view is current against its neighbors'
calibrations, not the overhead, and is localized again whenever one of those
neighbors is. `--no-neighbor-priors` turns the phase off.

The same flag is the manual seed this Decision deferred: a pose known any other
way, for example from the stage's position at that grid cell, written as a
one-view calibration, is a prior as well. A view that matches no neighbor and
not the overhead still needs one.

### 3. Structure from the hand-held views, triangulated from the mesh poses

The strongest signal in the data is hand-held IR against hand-held IR: same
camera, same band, same session. So the set is matched on its own, with the
existing `openmvg.py` wrappers (`init_sfm_generic`, `compute_features`,
`compute_matches`, `geometric_filter`), starting K from EXIF and the sensor
database as the import already does.

The match graph is split into connected components, and each component's
tracks are triangulated from its views' **mesh-only poses**
(`mvg_compute_known`, direct mode) -- not reconstructed from scratch. Views in
no component are **singletons**, localized individually through Decision 2
alone.

*Amended after the first real plate.* This originally ran incremental SfM
(`mvg_sfm`) per component, and the joint adjustment re-triangulated its tracks
into the mesh's frame. On PHerc0128 Cr04 it never started: a plate is nearly
flat and hand-held views of it look nearly straight down, which is the
degenerate case for the relative pose incremental SfM initializes from, and
every component failed with no tie points. Every view already has a pose from
Decision 2 before this phase runs, so nothing needs solving -- the tracks need
only intersecting. The adjustment still re-triangulates them and keeps only
which keypoints are one point. On Cr04 that gave 8737 tracks from three views,
none rejected.

*Amended after PHerc118 Cr07 (35 views, 32 localized).* Two things cost every
tie point there, and neither said so above a warning:

- **The group scene kept the set's view ids.** OpenMVG's pair-file reader
  refuses any id not below the scene's view count, so once three views in the
  middle of the set failed to localize, the group's matching was refused, the
  group was dropped, and the set was adjusted with no ties. The group scene is
  now renumbered from 0 and its pairs translated; `adjust` matches tie views
  by filename, so the numbers are the scene's alone.
- **The tracks were cut at 4 px under the mesh-only poses** -- by OpenMVG's
  default residual threshold, and again in `adjust`. Those poses carry the
  very misregistration the ties are there to remove, and the starting K has
  none of the distortion that displaces the frame edges, where every overlap
  is. On Cr07 the cut kept none of 1384 tracks between the two views QA found
  10.5 px apart, and 71% of tracks observed near the corners against 95% near
  the center. Both cuts are now loose (16 px, `--tie-max-px`); `adjust`
  solves once with f and the principal point held, re-triangulates every
  track under that solve's poses and distortion, and cuts at 4 px
  (`--tie-final-px`) before the joint solve proper.

With both fixed, Cr07's ties reached the adjustment (86414 of 86426) and
changed nothing: pair QA went from 32 failing pairs to 40. The starting focal
was a guess, 5080 px, with no EXIF and no specs to replace it, and the focal
curve was flat with ties as without, so every view stayed at it. A ladder of
*held* focals, each adjusted with the ties and graded by pair QA (the
independent check, Decision 6), found what the cost could not:

| focal (px) | pass | review | fail | median shift | p90 |
|---|---|---|---|---|---|
| 5080 | 26 | 21 | 47 | 3.16 | 8.34 |
| 13000 | 51 | 31 | 12 | 0.87 | 3.24 |
| 18000 | 66 | 23 | 5 | 0.67 | 2.44 |
| 24000 | 57 | 35 | 2 | 0.68 | 1.92 |
| 32000 | 44 | 47 | 3 | 1.09 | 2.51 |
| 45000 | 39 | 49 | 6 | 1.25 | 2.79 |

The adjustment's own cost moved by under 1% across 13000-45000. Pair QA has
a minimum, between 18000 and 24000, and at it the doubling the combined
texture showed is under a pixel for the median pair. So on a set this
nadir, a flat cost curve does not mean the focal is unobservable -- only that
the cost is the wrong instrument for it.

That ladder needed one more change. A held focal far from the one the views
were solved at left every pose at the wrong standoff, its tracks triangulated
apart, and the first cut kept none of them (at 45000, 0 of 86426). `adjust` now
moves each camera along its optical axis until its anchors' median depth scales
with the focal, before any cut.

### 4. K is solved in the mesh-anchored adjustment, once, across all groups

One shared intrinsic -- focal, principal point, k1–k3 -- adjusted together with
every pose, with the mesh points **fixed** and the tie points free. All groups go
into one adjustment: they share no tie points but they share the camera, which
pools every group's tilt variety into the one solve that needs it. The tie
points start where the mesh-only poses and the starting K triangulate them
(Decision 3), and K is freed in the adjustment that follows.

The two kinds of evidence constrain different parameters, and the design leans on
that: distortion comes mainly from the tie points, which are dense at the frame
edges where distortion lives; focal and principal point come mainly from the
fixed mesh points seen at varied tilts -- in effect Zhang's calibration, with the
object as the board.

Whether focal is observable is **measured on every run**, never assumed. The
method is ADR 0011's: hold f at a ladder of values, re-solve, report the cost
curve. A clear minimum is reported with its width. A flat curve -- ADR 0011's
overhead result, no minimum from 18000 to 26000 px -- means this data does not
determine K; the report says so, and K must come from a board calibration or a
previous run of the same camera. The report carries each group's tilt spread so a
flat curve can be traced to its cause.

**A flat curve means no adjusted K is emitted.** It is not a weak measurement
of the focal but none, and the adjustment does not stay put: it drifts along the
focal/standoff degeneracy while its residuals *improve*. Measured on untilted
synthetic views (`tests/test_localize_synthetic.py`, `TestAdjustUntilted`):
f 1600 -> 11652, k1 0 -> -2.44, every camera 377 units from the truth, anchors
reprojecting at 0.17 px against 0.31 before. The divergence gate cannot catch
this, being a reprojection test. So when the curve is flat and K is not fixed,
every view keeps its mesh-only calibration at the starting K, the report's
`intrinsic_emitted` says `start`, and the run warns. On tilted views the same
fixture recovers f to 0.03%, the principal point to 0.3 px and k1 to 0.002, with
the curve's ends 30-38x its minimum.

The stakes are asymmetric. A focal error absorbed into standoff projects the mesh
almost identically from near the solved pose, so it costs texture alignment only
in proportion to relief. A distortion error displaces the frame edges regardless.

*Amended after the first real plate (PHerc0128 Cr04, three near-nadir views,
tilts of 1-3 degrees).* Two things were wrong:

- **The flatness line was too low.** At 1% the curve passed with its ends at
  1.03x and 1.05x its minimum, and the "observed" focal came with the principal
  point moved 161 px and an overlapping pair worse than before the adjustment
  (0.82 -> 2.02 px coherent shift). The line is now 25%, provisional, between
  that plate and the synthetic tilted views' 30-38x.
- **A flat curve threw away the distortion with the focal.** Focal and principal
  point ride the tilt; radial distortion does not, since no pose can absorb it.
  So a flat curve now holds f and the principal point at the starting K and
  re-solves for distortion alone, and `intrinsic_emitted` says `distortion`.
  On Cr04 that measured ~4 px of displacement at the frame corner. Taking it
  out cut the radial error between each view and its render from +4.8 to
  +9.5 px at the corner (mesh-only) to -2.3 to +2.3 px, and both pairs passed
  (0.06 and 0.97 px). The untilted synthetic fixture recovers k1 at the held
  focal's scale, with no camera moving more than a unit. `start` is now only
  the fallback for a distortion-only solve that fails or is not a physical
  camera.

k2 and k3 are freed only when there are tie points. On a narrow lens the
r^4 and r^6 terms are nearly collinear with r^2 over the frame -- Cr04's corner
is at normalized radius 0.24 -- so their coefficients come out large
(k2 = 2.6, k3 = -39 with ties) while describing an ordinary monotone curve.
Anchors alone see them only through the mesh's error, so without ties only k1
is adjusted.

A ChArUco board shot with the same camera, lens and focus is **optional**: a
check on the self-calibrated K, or its replacement where the curve is flat.
Focus was fixed for the capture, so there is one K and no per-view focal term.

### 5. No movement is assumed, and checked

The hand-held images come from a different session than the mesh, with no record
of handling in between. This design **assumes no fragment moved**: the plate is
then the arrangement the mesh describes, up to a rigid motion of the whole plate
that the poses absorb, and a group's tie points, triangulated from mesh-only
poses, describe the same surface the anchors do. Decision 4's joint adjustment
rests on that.

The assumption is cheap to check and silent when wrong -- tie points and mesh
anchors pulling against each other converge somewhere plausible -- so it is
checked rather than trusted:

- the joint adjustment uses a robust loss;
- every view is **also** solved against the mesh alone, and the report gives each
  view's divergence between the two poses. Under the assumption it is small;
  a view where it is not is flagged, and its mesh-only pose is the one emitted.
  Agreement with the mesh outranks agreement with the set;
- the sample square is masked in the overhead matching regardless. It is not a
  fragment, and ADR 0011 §5 measured it moving between captures of one plate.

Aligning independently moved pieces separately is **out of scope**. If the
divergence check fires on more than an occasional view, the assumption is wrong
for that plate and this ADR is reopened, not patched.

*Measured on PHerc118 (Pezzo 2 and Pezzo 7), with tie points working.* The
check fires on far more than an occasional view: 5-13 views on each of six
crops (Cr05-Cr10, 22-32 views each), with each view's anchor RMS rising 0.2-3.3 px under
the joint solve, smoothly, with no second cluster. What it measures is not
the divergence between two poses but how much worse the anchors fit. The
anchors carry the misregistration the tie points exist to correct, and fit at
3.5 px RMS on their own, so the joint solve fits them worse whenever it does its
job. Pair QA, which is independent of both, says the flagged views'
joint poses are the better ones. Cr02's 25 localized views, with K held at
f = 24000 px (`--fix-intrinsic`):

| `--divergence-px` | flagged | pass / review / fail | median | p90 | worst |
|---|---|---|---|---|---|
| 1 (default) | 10 | 19 / 33 / 15 | 1.59 | 4.10 | 6.67 |
| 1000 (off) | 0 | 46 / 18 / 3 | 0.58 | 2.09 | 3.85 |

With K free and the check off, the grades were 43 / 22 / 2, so the gate, not the
focal, is what left Cr02's seams misregistered. "Free" here is what the
flat focal curve leaves anyway: f and the principal point held at the starting
K, and distortion adjusted. `--fix-intrinsic` holds distortion as well, and
Pezzo 1 (Cr01, 19 views, no view flagged) shows that costs something. Free, it
graded 16 / 26 / 1 (median 1.16 px). With K held at any f from 18000 to
45000 px and distortion held at zero, it graded 11-12 / 27-31 / 1-5, with medians
of 1.45-1.61 px. Where the starting focal is already in the right range, leave
K free. The check therefore does not detect a
moved fragment at this threshold, and on these plates it removes the
correction from about a third of the views. `pgs-localize-set --divergence-px`
now reaches it, and is part of what the adjustment is current against. The
default stays at 1 until a moved fragment has been measured, because only that
can set the line between it and this.

*Measured again on PHerc118 Cr06, against a ground truth.* Bands 0950-40-a and
0950-40-b are the same frames: at every grid position the two raw images agree
to within 1.4 px, as a translation that varies by only 0.04-0.2 px across the
frame. Their true poses are therefore the same. Each band was localized on its
own (K free, the gate at its default of 1). Projecting the mesh through a's pose
and b's pose for the same frame, and subtracting the raw offset, measures how
far apart the two solves put the same surface point. That is localization error
and nothing else: no movement, no band gap, no lens difference (the two fitted
distortions agree to 0.2 px at the corner).

| emitted pose | views | a vs b, RMS px |
|---|---|---|
| joint in both runs | 21 | 0.15-1.30, one at 2.08 |
| mesh-only in either run, as emitted | 11 | 2.40-28.8 (x03y06: 28.8 RMS, 71 max) |
| the same 11, using their joint poses | 11 | 0.18-2.90 (x03y06: 0.63) |

The gate flagged 10 views in a and 7 in b, 11 in all. The joint poses are on
disk for every view (`joint/sfm_data.json`), so the last row is the gate turned
off, not a rerun.

The gate fires where the mesh-only pose is weakest. Six of the 11 views have
under 75 anchors, against 94-436 for most views, and some have them in a strip
(x02y06: 1617 × 487 px). Those anchors pin the pose down poorly, so the joint
solve moves it far and the anchor RMS rises past the threshold. The mesh-only
pose the gate then keeps is not a reliable reference: two mesh-only solves of
one frame disagree by up to 29 px RMS, so at least one of them is that far off.
A flagged view also keeps its mesh-only calibration file, whose distortion is
zero, while its neighbors get the adjusted distortion (2.7-2.9 px at the
corner). The two disagree about the lens as well as the pose.

On these plates the gate hurts more than it helps. Agreement between a and b
shows the joint poses are consistent, not that they are accurate. The
independent evidence is Cr02's pair QA above, which points the same way. The
gate has not yet caught a moved fragment. It cannot tell a moved fragment from
the correction the tie points exist to make, and it removes that correction
from views that need it most. Until a moved fragment has been measured, run
PHerc118 with `--divergence-px 1000`. A check that could detect movement would
look for what only movement leaves: a cluster of anchor residuals under the
joint pose that point the same way, inside a region whose tie points fit.

*Tilt outliers.* With the gate off, PHerc118 Cr08 0800-40-b came out with
pair QA at 70 pass / 17 review / 2 fail, against 51 / 22 / 16 with it on, yet
its combined texture was visibly warped. One view did it: x04y01 (56 anchors,
overlaps of 0.14-0.39) ended the joint solve with its optical axis 22 degrees
from the set's median. The next were x05y01 at 5.5 and x05y02 at 3.5, both
also weakly anchored (19 and 41), and the rest within 1.7. Its mesh-only
pose, which the gate had emitted the run before, was at 9.6. The pairs it
belongs to graded 0.7, 2.6 and 4.3 px: a view tilted that far is foreshortened
by about 7.5% along one axis, which spreads its overlaps' tile shifts across
the overlap rather than moving them together, and the median shift QA grades
stays small.

The cause is the degeneracy the flat focal curve already measures. On a
near-nadir set, tilting a view and sliding it sideways move its image almost
alike, so a view with few anchors and thin overlaps can end tilted far from
its neighbors at nearly no cost. The mesh-only pose is no refuge: in the run
with the gate on, the mesh-only views it emitted sat at 10.5, 17.5 and 19.3
degrees.

Across the joint solves of 70 PHerc118 crops (every `joint/sfm_data.json` in
the ECC runs), the views lie within 2.6 degrees of their set's median axis,
with the median view at 0.3-1.2; past that they are few and far apart, at 3.2
to 22 degrees. So, when the focal curve is flat, `adjust` measures each view's
angle from the set's median optical axis and re-solves any past
`--tilt-max-deg` (default 3) with its axis held at the median, K held as
emitted, and every other pose and tie point free to settle around it. That is
cheap where the median is right, which is what the degeneracy means. Such a
view is emitted at that pose and is exempt from the divergence gate: holding
its tilt is what makes its anchors fit worse. A set whose focal the curve
determines was tilted on purpose (this Decision's own advice), so it is never
checked. QA reports every view's angle from the median and, when `adjust`
checked, fails one past the same threshold, so a view the check could not
hold, or a mesh-only view emitted at a bad tilt, still shows. The 3 degrees is
provisional, set between the two clusters above; the view it held on Cr08 has
not yet been measured against a ground truth.

### 6. QA: what is independent and what is circular

Agreement with the IR940 texture is **circular** -- that texture is what the
views were registered to -- so it shows convergence, not accuracy. It is
reported, labeled as such, and gates nothing.

Agreement with the overhead 940 image is **partly independent**. The overhead
pose is a separate solve, and here it supplies only the prior; the emitted pose
comes from the rig mesh. So two solves that disagree reveal an error in one of
them -- but both rest on the same mesh, so an error in the mesh they would share.

The checks that gate:

| check | what it catches |
|---|---|
| Per-view held-out score (ADR 0011's checkerboard), against the *joint* K | A poor fit. Bounds the fit, not the registration. |
| Overlap consistency: two overlapping views projected onto the mesh and compared, IR against IR | Misregistration as doubling. Independent of the overhead entirely. |
| Per-view divergence, mesh-only vs joint (Decision 5) | A violated no-movement assumption. In practice, at the default threshold, it fires on the correction rather than on movement, and makes registration worse (Decision 5, Cr02 and Cr06) |
| Focal cost curve (Decision 4) | An undetermined K |
| Per-view angle from the set's median optical axis, on a near-nadir set (Decision 5) | A view tilted away from its neighbors: a foreshortening the pairs' median shift does not see |
| Hand-held and overhead 940 projected onto the mesh and compared | Disagreement between two separate solves. Not an error in the mesh they share. |
| `--qa-render` overlay per view | Frame errors, which ADR 0011 showed are invisible to every residual |

The reconstruction's floor (Decision 2) is stated in every report as the accuracy
bound, and is why more views do not lower it.

**The comparisons are graded on the coherent shift, not the typical one.**
`pgs-localize-joint qa` warps one image into another view through the mesh and
phase-correlates them tile by tile. Misregistration moves the tiles together;
per-tile noise points every way. So the graded value is the length of the
tiles' *median shift vector*, and the median shift *magnitude* is reported only
as spread. Grading the magnitude was tried first and is wrong: a magnitude cannot
be negative, so noise alone gives it a floor. Measured on the synthetic plate,
calibrations known to be within ~0.5 px graded at 0.7-1.9 px that way -- the
circular check, against the very texture they were solved on, at 0.7 -- and at
0.09-0.49 px as a coherent shift. A view moved 0.3 units (~8 px) still fails
every pair it is in. Comparisons on fewer than 10 tiles are reported and not
graded. The review and fail lines (1 and 3 px) are provisional.

### 7. Output

- One one-view calibration per view, the shape `pgs-retexture --calibration`
  reads today, with a `pinhole_radial_k3` intrinsic. `utils/visibility.py`
  already applies k1–k3 when it projects vertices.
- A set-level openMVG scene and one camera file carrying the shared K.
- A manifest recording which overhead calibration, which mesh and which band the
  set was localized through. Re-registering the overhead view or re-reconstructing
  the mesh makes every hand-held calibration made from them stale; the manifest
  is how that is detected.
- Texturing is a per-view, per-modality `pgs-retexture --calibration` run. The
  projective UVs depend only on camera and mesh, so one OBJ per view serves every
  modality by swapping `map_Kd` (ADR 0002).

*Amended: one mesh from every view, on request.* `--combined-texture` also
textures the mesh once from all the localized views together: their deliverable
calibrations merged into one openMVG scene, then `openMVG2openMVS` and
`TextureMesh`, the path capture retexture already takes. `TextureMesh` gives each
face to one view and levels the seams; it never averages two views, so a
residual misregistration shows as a step at a seam, not a ghost. It is a
resampled atlas, ADR 0002's objection, which is why it is an addition beside the
per-view meshes and not a replacement. On CR04's seven views the atlas's texels
came out finer than the photos' pixels (about 0.0030 against 0.0048 mesh units),
so the loss is one resampling, and the papyrus showed no seams at full
resolution. The run's mask is undistorted per view and handed to `TextureMesh` beside
each image, because without it the lens vignette's corners textured the plate's
margins.

*Amended: the vignette mask is voted, per lens setup.* `--vignette-mask` used
to make one mask from the set's first image: the dark region connected to its
corners. On PHerc 2 Cr01 that image had dark papyrus touching its left edge, so
the mask swallowed a band about 720 px wide down the left of every view (14.6%
of the frame against the vignette's 2.5%); the strip ends were matched by
nothing and textured by nothing. Every image now finds its own vignette, and a
pixel is masked where at least 85% of the images shot with the same lens setup
agree. The papyrus moves between shots and the vignette does not, so the vote
removes it. Short of unanimity, so one overexposed shot cannot shrink the mask.
Setups are told apart by image size and by how far the vignette reaches in
along each corner's diagonal (median of the four differences, so one corner
touched by papyrus does not move an image): on the same plate, the 1000 nm
close-ups' vignette reaches about 55 px further than the hand-held shots', and
voting the two together sized a mask for neither. Each image's own vignette is
scored against its group's (`reference/vignette/groups.json`), and one that
disagrees is logged. The mask is now one of each view's localization inputs:
it was not, so a changed mask silently kept every pose made under the old one.

### 8. An optional component, in this repository

Nothing in `pgs-recon`'s pipeline changes: this runs after a finished
reconstruction and only reads it. The dependency is one-way -- the component
imports from the core, the core never imports it.

| piece | form |
|---|---|
| C++ joint tool (provisional name `pgs-localize-joint`) | A new target in `dependencies/utilities/`, built unconditionally with the other C++ tools. *Amended:* it was first proposed behind a CMake option (`PGS_BUILD_VIEWSET`, default OFF) so the published image stayed unchanged; the option was dropped once the tool had to ship in the image. It needs an installed Ceres, so the superbuild now builds Ceres by default (`BUILD_CERES`) |
| Python orchestrator (provisional `pgs-localize-set`) | Its own subpackage (provisional `pgs_recon/viewset/`), one console script, an optional pip extra if it needs dependencies. Uses `utils/recon_dir.py`, `sfm_json.py`, `images.py`, `visibility.py`, `openmvg.py` and `toolchain`; calls `pgs-retexture` as a subprocess, since apps may not import each other |
| Resumability | Its own: a view whose calibration and report exist and match the recorded inputs is skipped. **Not** `StageTracker`, which is bound to `pgs-recon`'s `STAGES` tuple and `pipeline_shape`; generalizing it would change the core this component must not touch |

Two changes to existing code are unavoidable, both additive:

1. **`localize_core`.** The `localize_*` sources compile straight into the
   `pgs-localize` executable today. They move into a static library both targets
   link. A build change, not a behavior change.
2. **The texture-validity mask** becomes a field of the renderer's output.
   `pgs-localize` does not consume it, so its behavior -- and every number in
   ADR 0011, measured without it -- is unchanged. `--self-test` covers the
   renderer either way.

The separate render camera, the reusable overhead position map, correspondence
export and the joint adjustment all live in the new tool. Any of them may later be
offered back to `pgs-localize` as flags; nothing here depends on that.

## Phase 1: the spike that decides this

Run on a handful of hand-held views from one or two plates, before any of
Decision 8 is built. Spike code stays outside the package. The IR reference mesh
in (a) below is the rig IR940 capture, applied by capture retexture
(Decision 2).

| measure | how | fails if |
|---|---|---|
| **Footprint** | Seed a few views by hand, resect, report each footprint in overhead pixels, IR940 atlas texels and mm | Footprints of a few hundred overhead pixels -- too little to find against the whole plate. Not fatal: match each *group's* combined footprint instead (Decision 3 already builds groups) |
| **Correspondence** | Correct matches per view against (a) the IR reference render, locally normalized, (b) a geometry-only shaded-relief render, (c) both. With and without the validity mask | Most views below ADR 0011's inlier fail gate (64) in every configuration |
| **Lighting** | (a) vs (b) above | (a) poor where (b) is good: shading is the obstacle -- carry (b) forward. ADR 0011's 940-vs-1050 control makes band the unlikely cause |
| **Prior without seed** | Each view, resampled to overhead pixel scale, against the overhead image | It does not find the seeded location for most views |
| **No-movement assumption** | Residual maps within each view; the `--qa-render` overlay | Residuals that split into clusters, or visible non-rigid change. Not a design fork: the assumption is wrong for that plate (Decision 5) |
| **Focal** | Focal cost curve over the seeded views with free K | Flat. Not fatal: board calibration (Decision 4) |

**Go** if correspondence and prior-without-seed pass. Lighting and focal failures
change which path is taken; correspondence or prior failing reopens Decision 2.
The results are recorded in this ADR, which then becomes accepted or is amended.

## Ordered tasks

Each phase depends on the one before it unless noted.

0. **Glossary.** Add *hand-held camera* (an **overhead camera**'s counterpart:
   many poses, not one), *view set*, and *IR reference mesh* to `CONTEXT.md`.
   Independent of everything else.
1. **Spike** (above). Ends with a written go/no-go in this ADR.
2. **Core seams.** Extract `localize_core`; add the texture-validity mask to the
   render output. Done when `pgs-localize --self-test` passes and `pgs-localize`'s
   output on an existing dataset is bit-identical to before.
3. **Per-view localization in `pgs-localize-joint`.** The overhead backend
   (matching against the overhead image, lifted through a precomputed overhead
   position map), render-and-match against the IR reference mesh with the mask,
   per-view held-out scores, correspondence export. Done when a singleton view
   localizes with no seed.
4. **Joint adjustment.** Shared K and distortion across all groups, mesh points
   fixed, tie points free, robust loss; the focal cost curve; per-view divergence.
   Done when the spike's plates produce a K whose curve has a minimum, or a report
   that says it does not.
5. **Orchestrator `pgs-localize-set`.** Inputs found through `recon_dir`; IR
   reference mesh built through `pgs-retexture --capture`, or reused when the
   run already has one; hand-held SfM split into groups
   through the `openmvg.py` wrappers; the C++ tool driven per set; per-view
   resume; batch retexture; the manifest of Decision 7.
6. **QA.** Overlap consistency between hand-held views; the overhead
   comparison, labeled partly independent; the reconstruction's floor in every
   report; the circular check reported and labeled.
7. **Tests, build and docs.** stdlib tests that skip without the binary, in the
   pattern `tests/` already uses; the CMake option; whether the published image
   turns it on; a CLAUDE.md section. This ADR's status updated from what the
   corpus measured.

## Not settled

- **Footprint**, in overhead pixels and in IR940 atlas texels. Phase 1 measures
  it.
- **The floor for this camera.** ADR 0011's ~2 px was measured on the overhead
  camera; how the mesh-and-texture floor translates to a closer, shorter-focal
  camera is unknown.
- **Assumptions taken as given:** no fragment moved between sessions; focus was
  fixed. The first is checked per view (Decision 5); the second is not checkable
  from the data short of a per-view focal term, which the design leaves out.
- **Gate thresholds for divergence and overlap consistency.** No data exists to
  set them. ADR 0011's held-out gates were measured on the overhead camera and
  may not transfer to a shorter-focal, tilted camera; they are a starting point,
  to be re-measured.
- **Provisional names** -- `pgs-localize-joint`, `pgs-localize-set`,
  `pgs_recon/viewset/` -- until the code lands. (`PGS_BUILD_VIEWSET` was on
  this list too, and was dropped rather than renamed.)
