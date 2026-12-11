"""The phases of a view-set run, in order (ADR 0013).

Each phase is one function taking the plate, the output root and the options,
and returning what the next phase needs. :func:`run` is nothing but their
sequence, so the order is readable in one place, as ``run_pipeline`` is for
``pgs-recon``.

What may fail without stopping the run is what the ADR treats as evidence
rather than as the answer: one view failing to localize (it is reported and
not emitted), and one group's tie points failing to triangulate (it
contributes none). A view that fails only because the overhead gave it no
prior is tried once more from its matched neighbors' poses first.
Everything else stops the run.
"""
import json
import logging
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import (Callable, Dict, List, NamedTuple, Optional, Sequence,
                    Tuple)

from pgs_recon import openmvg, openmvs, toolchain
from pgs_recon.toolchain import cam_db, run as run_tool
from pgs_recon.utility import ToolFailed
from pgs_recon.utils.images import prepare_8bit_image
from pgs_recon.utils.mesh_staging import ensure_ply_mesh
from pgs_recon.utils.sfm_json import fix_polymorphic_registration
from pgs_recon.viewset import groups as groups_mod
from pgs_recon.viewset import combined, layout, manifest, overhead, tools
from pgs_recon.viewset.inputs import (Overhead, PlateInputs, Prior, Reference,
                                      Strategy)

logger = logging.getLogger(__name__)

#: OpenMVS ``--empty-color`` for faces no rig camera saw. Magenta, because the
#: IR reference texture is gray and so a chromatic texel can only be empty --
#: which is what lets the renderer's validity mask (ADR 0013 Decision 2) find
#: them *before* the render is converted to gray, where magenta would be an
#: ordinary mid-gray. 0xFF00FF reads the same in RGB and BGR order.
EMPTY_COLOR = 0xFF00FF

#: OpenMVG's ``-c`` for ``pinhole_radial_k3``: the lens has visible edge
#: distortion, so pinhole is not an option (ADR 0013 Context).
CAMERA_MODEL_RADIAL3 = 3


class Options(NamedTuple):
    """The run's knobs, as the CLI resolved them."""
    camera: Optional[Path] = None   # starting K: EXIF-derived, board, or prior run
    fix_intrinsic: bool = False     # hold K at ``camera`` (board-calibrated)
    focal_sweep: Optional[str] = None
    divergence_px: Optional[float] = None  # adjust's gate; None: its default
    tilt_max_deg: Optional[float] = None   # adjust's tilt check; None: default
    mask: Optional[Path] = None     # query pixels never to match (sample square)
    vignette_mask: bool = False     # vote a vignette mask per lens setup
    threads: Optional[int] = None
    jobs: int = 1                   # views localized or textured at once
    neighbor_priors: bool = True   # no overhead prior: try matched neighbors
    skip_texture: bool = False
    combined_texture: bool = False  # also one mesh textured from every view


def run(plate: PlateInputs, strategy: Strategy, output: Path,
        opts: Options) -> None:
    meta_path = layout.manifest(output)
    meta = manifest.load(meta_path)
    # Every binary this run executes lands in its own manifest's ``commands``,
    # through the same chokepoint pgs-recon records through.
    toolchain.configure(recorder=toolchain.Recorder(
        meta.setdefault('commands', {})))
    meta['strategy'] = {'reference': strategy.reference.value,
                        'prior': strategy.prior.value,
                        'reasons': list(strategy.reasons)}

    reference = build_ir_reference(plate, strategy, output)
    if strategy.prior is Prior.VIRTUAL_OVERHEAD:
        plate, position_map = render_virtual_overhead(plate, reference,
                                                      output, opts)
    else:
        position_map = render_overhead_position_map(plate, reference, output,
                                                     opts)
    masks = view_masks(plate, output, opts)
    _check_provenance(meta, plate, reference)
    manifest.write(meta_path, meta)

    imported = import_set(plate, output, opts.camera)
    camera = starting_camera(imported, output, opts)

    # Each view is localized against the mesh alone, needing nothing from the
    # groups -- so it runs first, and a set's views are localized even while
    # the group solve below is unbuilt or fails.
    localized = localize_views(plate, reference, position_map, camera, masks,
                               output, opts, meta, meta_path)

    pairs = match_set(imported, output, opts)
    if opts.neighbor_priors:
        localized = localize_from_neighbors(plate, reference, camera, masks,
                                             pairs, localized, output, opts,
                                             meta, meta_path)

    split, tie_scenes = reconstruct_groups(imported, localized, pairs, output)
    meta['groups'] = {'groups': [list(g) for g in split.groups],
                      'singletons': list(split.singletons),
                      'solved': [str(s) for s in tie_scenes]}
    manifest.write(meta_path, meta)

    adjust_views(localized, tie_scenes, camera, output, opts, meta, meta_path)
    qa_views(plate, strategy, reference, localized, output, opts, meta,
             meta_path)
    if not opts.skip_texture:
        texture_views(plate, localized, output, meta, meta_path,
                      jobs=opts.jobs)
        if opts.combined_texture:
            texture_combined(plate, localized, masks, output, opts, meta,
                             meta_path)


# --- Phase 0: the IR reference (Decision 2) ---------------------------------


def build_ir_reference(plate: PlateInputs, strategy: Strategy,
                       output: Path) -> Path:
    """The mesh every view is matched against, building it if need be.

    Built through ``pgs-retexture`` as a subprocess -- apps may not import each
    other, and its command line is its contract.
    """
    if strategy.reference is Reference.PROVIDED:
        return plate.ir_reference_mesh

    target = layout.ir_reference_mesh(output)
    if target.exists():
        logger.info(f'IR reference mesh exists, reusing: {target}')
        return target
    target.parent.mkdir(parents=True, exist_ok=True)

    command = _retexture() + ['-r', plate.recon_dir, '--mesh', plate.mesh,
                              '--output-mesh', target,
                              '--working-dir', layout.reference_dir(output)]
    if strategy.reference is Reference.RIG_IR940:
        # Capture retexture: every rig camera in the IR940 capture contributes.
        command += ['-i', plate.rig_ir_capture.scan_dir,
                    '--capture', plate.rig_ir_capture.capture,
                    '--empty-color', EMPTY_COLOR]
        if plate.sfm_transform is not None:
            command += ['--sfm-transform', plate.sfm_transform]
    else:
        # Fallback: projective texture from the overhead 940 view. Untextured
        # faces carry no UVs at all here, which the renderer already sees.
        command += ['-i', plate.overhead.image,
                    '--calibration', plate.overhead.calibration]
    run_tool(command)
    return target


def render_overhead_position_map(plate: PlateInputs, reference: Path,
                                 output: Path, opts: Options) -> Path:
    """World position per overhead pixel, rendered once for every view."""
    target = layout.overhead_position_map(output)
    record = layout.inputs_record(target)
    inputs = {'reference': manifest.fingerprint(reference),
              'overhead_calibration':
                  manifest.fingerprint(plate.overhead.calibration)}
    if plate.sfm_transform is not None:
        inputs['sfm_transform'] = manifest.fingerprint(plate.sfm_transform)
    reason = manifest.artifact_stale_reason((target,), record, inputs)
    if reason is None:
        logger.info(f'Overhead position map current, reusing: {target}')
        return target
    logger.info(f'Rendering the overhead position map ({reason}): {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    tools.position_map(plate.overhead.calibration, reference, target,
                       sfm_transform=plate.sfm_transform,
                       threads=opts.threads)
    manifest.record_artifact(record, inputs)
    return target


def render_virtual_overhead(plate: PlateInputs, reference: Path,
                            output: Path,
                            opts: Options) -> Tuple[PlateInputs, Path]:
    """The overhead, rendered from ``reference`` by a camera above it.

    Returns the plate with that overhead in place of the absent one, so every
    later phase reads it exactly as it would a registered capture, and the
    position map, which the same render writes. Re-rendered whenever the
    reference is not the one it was rendered from.

    The calibration is built in the reference mesh's own frame, so no
    ``sfm_transform`` applies to it.
    """
    cal = layout.virtual_overhead_calibration(output)
    image = layout.virtual_overhead_image(output)
    position_map = layout.virtual_overhead_position_map(output)
    made = (cal, image, position_map)
    record = layout.inputs_record(image)
    inputs = {'reference': manifest.fingerprint(reference)}
    reason = manifest.artifact_stale_reason(made, record, inputs)
    if reason is None:
        logger.info(f'Virtual overhead current, reusing: {image}')
    else:
        bounds = overhead.obj_bounds(reference)
        cal.parent.mkdir(parents=True, exist_ok=True)
        cal.write_text(json.dumps(
            overhead.calibration(bounds, image.name, root=cal.parent),
            indent=1))
        logger.info(f'Rendering a virtual overhead of {reference} ({reason}): '
                    f'{image}')
        tools.position_map(cal, reference, position_map, output_image=image,
                           threads=opts.threads)
        manifest.record_artifact(record, inputs)
    return plate._replace(overhead=Overhead(cal, image)), position_map


def view_masks(plate: PlateInputs, output: Path,
               opts: Options) -> Dict[str, Path]:
    """Each view's mask, by stem: ``--mask`` for every view, its lens setup's
    voted vignette mask, or none at all."""
    if opts.mask is not None:
        return {p.stem: opts.mask for p in plate.images}
    if opts.vignette_mask:
        return make_vignette_masks(plate, output)
    return {}


def make_vignette_masks(plate: PlateInputs, output: Path) -> Dict[str, Path]:
    """The lens vignette's masks, one per lens setup, each voted for by every
    image shot with it (:mod:`.vignette`).

    Remade whenever an image or a voting parameter changed -- never reused
    just because a mask exists, which is how a mask made from one image used
    to outlive that image's removal. A remade mask whose pixels did not change
    is not rewritten, so views localized through it stay current.
    """
    # OpenCV only when asked for: the rest of the planner runs without it.
    from pgs_recon.viewset import vignette
    report_path = layout.vignette_report(output)
    record = layout.inputs_record(report_path)
    inputs = {f'image:{p.stem}': manifest.fingerprint(p)
              for p in plate.images}
    inputs['parameters'] = {
        'path': 'parameters', 'dark': vignette.DARK, 'grow': vignette.GROW,
        'quorum': vignette.QUORUM, 'split': vignette.SPLIT,
        'split_min_px': vignette.SPLIT_MIN_PX}
    reason = manifest.artifact_stale_reason((report_path,), record, inputs)
    if reason is None:
        report = json.loads(report_path.read_text())
        masks = {stem: report_path.parent / g['mask']
                 for g in report['groups'] for stem in g['members']}
        if all(m.exists() for m in masks.values()):
            logger.info(f'Vignette masks current, reusing: {report_path}')
            return masks
        reason = 'a group mask is missing'

    logger.info(f'Voting vignette masks over {len(plate.images)} images '
                f'({reason})')
    groups = vignette.vignette_masks(plate.images)
    masks: Dict[str, Path] = {}
    report = {'notes': 'One mask per lens setup. "agreement" is each image\'s '
                       'own vignette against its group\'s mask '
                       '(intersection-over-union); below '
                       f'{vignette.AGREE} the image disagreed, and the vote '
                       'decided for it.',
              'groups': []}
    for k, g in enumerate(groups):
        target = layout.vignette_group_mask(output, k)
        vignette.write_mask(g.mask, target)
        stems = [p.stem for p in g.members]
        masks.update({s: target for s in stems})
        masked = float((g.mask == 0).mean())
        disagreeing = {p.stem: a for p, a in g.agreement.items()
                       if a < vignette.AGREE}
        report['groups'].append({
            'mask': target.name, 'members': stems,
            'masked_fraction': round(masked, 4),
            'corner_reach_px': g.reach,
            'agreement': {p.stem: a for p, a in g.agreement.items()},
            'disagreeing': sorted(disagreeing)})
        logger.info(f'Vignette group {k}: {len(stems)} image(s), '
                    f'{100 * masked:.1f}% masked, corner reach {g.reach} px '
                    f'-> {target}')
        if len(stems) < 3:
            logger.warning(f'Vignette group {k} has {len(stems)} image(s); '
                           f'too few to outvote dark scene at a corner: '
                           f'{", ".join(stems)}')
        for stem, a in sorted(disagreeing.items()):
            logger.warning(f'Vignette group {k}: {stem}\'s own vignette '
                           f'overlaps the group mask by only {a:.2f}; '
                           f'something dark touches its corners, or it is '
                           f'exposed differently. The vote decided for it.')
    if len(groups) > 1:
        logger.warning(f'The set looks like {len(groups)} lens setups '
                       f'(different vignettes); each gets its own mask. See '
                       f'{report_path}')
    manifest.write(report_path, report)
    manifest.record_artifact(record, inputs)
    return masks


def _check_provenance(meta: Dict, plate: PlateInputs, reference: Path) -> None:
    """Record what this run localizes through; invalidate every view if any of
    it changed since the manifest was written (Decision 7)."""
    current = {'mesh': manifest.fingerprint(plate.mesh),
               'reference': manifest.fingerprint(reference),
               'overhead_calibration':
                   manifest.fingerprint(plate.overhead.calibration),
               'overhead_image': manifest.fingerprint(plate.overhead.image)}
    if plate.sfm_transform is not None:
        current['sfm_transform'] = manifest.fingerprint(plate.sfm_transform)
    drift = manifest.provenance_drift(meta.get('provenance', {}), current)
    if meta.get('provenance') and drift:
        logger.warning('Run inputs changed since the last run -- every view '
                       'will be redone: '
                       + ', '.join(f'{k} {v}' for k, v in drift.items()))
        for record in meta['views'].values():
            record['status'] = 'stale-provenance'
    meta['provenance'] = current


# --- Phase 2: hand-held structure (Decision 3) ------------------------------


def import_set(plate: PlateInputs, output: Path,
               camera: Optional[Path] = None) -> Path:
    """Import the hand-held images as an OpenMVG scene, once.

    One shared intrinsic (``-g`` left at upstream's grouping default) in the
    radial-k3 model. Its K is ``camera``'s when one is given -- which is also
    what lets images with no EXIF focal import with an intrinsic at all, and
    without one the groups' tie points cannot be triangulated -- and otherwise OpenMVG's, from EXIF
    and the sensor database. That K is where every view starts.

    Redone whenever the images or ``camera`` are not the ones it was imported
    from. Its existence alone says nothing: an output root reused for another
    image set keeps the old scene, and every view then finds no group to tie
    into. Re-importing clears ``sfm/``, since the regions, matches and group
    triangulations under it were all made from the scene it replaces.
    """
    sfm_dir = layout.sfm_dir(output)
    imported = sfm_dir / 'sfm_data.json'  # OpenMVG picks this name
    record = layout.inputs_record(imported)
    inputs = {f'image:{p.stem}': manifest.fingerprint(p) for p in plate.images}
    if camera is not None:
        inputs['camera'] = manifest.fingerprint(camera)
    reason = manifest.artifact_stale_reason((imported,), record, inputs)
    if reason is None:
        return imported
    logger.info(f'Importing {len(plate.images)} hand-held images ({reason})')
    if sfm_dir.exists():
        shutil.rmtree(sfm_dir)
    sfm_dir.mkdir(parents=True)
    openmvg.init_sfm_generic(
        _common_dir(plate.images), output_dir=sfm_dir, cam_db=cam_db(),
        camera_model=CAMERA_MODEL_RADIAL3,
        intrinsics=_k_matrix(camera) if camera is not None else None)
    manifest.record_artifact(record, inputs)
    return imported


def _k_matrix(camera: Path) -> str:
    """A flat camera file's K as OpenMVG's ``-k`` string,
    ``"f;0;ppx;0;f;ppy;0;0;1"``."""
    keys = {}
    for line in Path(camera).read_text().splitlines():
        fields = line.split()
        if len(fields) == 2:
            keys[fields[0]] = fields[1]
    try:
        return (f'{keys["fx"]};0;{keys["cx"]};0;{keys["fy"]};{keys["cy"]};'
                f'0;0;1')
    except KeyError as e:
        sys.exit(f'{camera} has no {e.args[0]}; is it a camera file?')


def starting_camera(imported: Path, output: Path, opts: Options) -> Path:
    """The camera file every view starts from: ``--camera``, or the imported
    scene's EXIF-derived intrinsic written out as one."""
    if opts.camera is not None:
        return opts.camera
    target = layout.starting_camera(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(camera_file_from_scene(imported))
    logger.info(f'Starting K from EXIF: {target}')
    return target


def camera_file_from_scene(sfm_json: Path) -> str:
    """The first intrinsic of an OpenMVG ``sfm_data.json`` as a flat camera
    file (``localize_camera.hpp``): K and radial k1..k3, no pose.

    Refuses a scene with no intrinsic -- what OpenMVG's import leaves when the
    images carry no EXIF focal or the camera is not in the sensor database --
    rather than inventing a focal length.
    """
    data = json.loads(Path(sfm_json).read_text())
    intrinsics = data.get('intrinsics') or []
    if not intrinsics:
        sys.exit(f'{sfm_json} has no intrinsic: the images carry no usable '
                 f'EXIF focal length, or the camera is not in the sensor '
                 f'database. Pass --camera with a starting K.')
    value = intrinsics[0]['value']
    d = value['ptr_wrapper']['data']
    f = d['focal_length']
    cx, cy = d['principal_point']
    k = list(d.get('disto_k3', [0.0, 0.0, 0.0]))
    return (f'fx {f}\nfy {f}\ncx {cx}\ncy {cy}\n'
            f'width {d["width"]}\nheight {d["height"]}\n'
            f'k1 {k[0]}\nk2 {k[1]}\nk3 {k[2]}\n')


#: How far, in pixels, OpenMVG lets a group's track reproject under the views'
#: mesh-only poses before it drops it. Upstream's 4 cut the ties by the very
#: misregistration they exist to correct: on PHerc118 Cr07 it kept none of the
#: 1384 tracks between the two views QA found 10.5 px apart. ``adjust`` makes
#: the strict cut itself, once a first solve has moved the views (its
#: ``--tie-final-px``); this only has to match its first, loose one
#: (``--tie-max-px``).
TIE_TRIANGULATION_PX = 16.0


def match_set(imported: Path, output: Path,
              opts: Options) -> List[Tuple[str, str]]:
    """Describe and match the hand-held set; return the pairs that survived
    geometric filtering, as image *stems*.

    Reused while the imported scene is unchanged.
    """
    matches_dir = layout.matches_dir(output)
    made = (layout.filtered_matches(output), layout.surviving_pairs(output))
    record = layout.inputs_record(layout.filtered_matches(output))
    inputs = {'scene': manifest.fingerprint(imported)}
    if manifest.artifact_stale_reason(made, record, inputs) is not None:
        matches_dir.mkdir(parents=True, exist_ok=True)
        openmvg.compute_features(imported, output_dir=matches_dir,
                                 method='SIFT', preset='HIGH',
                                 threads=opts.threads)
        openmvg.compute_matches(imported, output=layout.putative_matches(output),
                                method='FASTCASCADEHASHINGL2')
        openmvg.geometric_filter(imported,
                                 matches=layout.putative_matches(output),
                                 output=layout.filtered_matches(output),
                                 output_pairs=layout.surviving_pairs(output))
        manifest.record_artifact(record, inputs)
    stem_of = {i: Path(name).stem
               for i, name in _view_files(imported).items()}
    return [(stem_of[a], stem_of[b])
            for a, b in groups_mod.read_pairs(layout.surviving_pairs(output))]


def reconstruct_groups(imported: Path, localized: Sequence[str],
                       pairs: Sequence[Tuple[str, str]], output: Path
                       ) -> Tuple[groups_mod.Groups, List[Path]]:
    """Split the matched set into groups, and triangulate each group's tie
    points.

    ``pairs`` are :func:`match_set`'s. Returns the groups, as image *stems*,
    and the triangulations that succeeded -- the tie scenes. A group that does
    not triangulate is dropped from the ties and the run goes on: ties are
    evidence, and every localized view is already anchored to the mesh on its
    own (Decision 5). Only a localized view has a pose to triangulate from, so
    a view that never localized is in its group but in none of its ties.
    """
    files = _view_files(imported)
    stem_of = {i: Path(name).stem for i, name in files.items()}
    id_of = {stem: i for i, stem in stem_of.items()}
    id_pairs = [(id_of[a], id_of[b]) for a, b in pairs]
    split = groups_mod.split([stem_of[i] for i in sorted(files)], list(pairs))
    logger.info(f'{len(files)} views: {len(split.groups)} groups '
                f'({", ".join(str(len(g)) for g in split.groups) or "none"}), '
                f'{len(split.singletons)} singletons')

    solved = []
    for index, group in enumerate(split.groups):
        # Only a localized view has a pose to triangulate from.
        members = {i for i, stem in stem_of.items()
                   if stem in set(group) and stem in set(localized)}
        if len(members) < 2:
            logger.warning(f'group {index}: {len(members)} of its '
                           f'{len(group)} views localized, so it contributes '
                           f'no tie points')
            continue
        pairs = [(a, b) for a, b in id_pairs if a in members and b in members]
        try:
            solved.append(_solve_group(imported, members, stem_of, pairs,
                                       index, output))
        except ToolFailed as e:
            logger.warning(f'group {index} ({len(members)} views) did not '
                           f'triangulate, so it contributes no tie points: {e}')
    return split, solved


def _solve_group(imported: Path, members: set, stem_of: Dict[int, str],
                 pairs: list, index: int, output: Path) -> Path:
    """Triangulate one group's matches from its views' mesh-only poses,
    returning the ``sfm_data.bin`` OpenMVG wrote.

    The poses are known, so nothing is solved from scratch. Incremental SfM was
    tried first and is the wrong tool here: a plate is nearly flat and the
    views look nearly straight down, which is the degenerate case for the
    relative pose it starts from -- on PHerc0128 Cr04 it failed to initialize
    on every pair. ``adjust`` re-triangulates each track again from the same
    poses and only keeps its observations, so what this contributes is which
    keypoints are one point.

    The imported scene is cut down to the group, its views renumbered from 0
    (:func:`_subset_scene` says why), and the group's pairs, translated to
    those numbers, are re-matched into a matches file of their own: the
    regions are shared, so re-matching a group costs only its own pairs.
    ``adjust`` finds a tie scene's views by image filename, so the numbers
    are this scene's alone.
    Reused while it is newer than every member's mesh-only calibration and
    than the set's matches it was cut from.
    """
    solved = layout.group_dir(output, index) / 'sfm_data.bin'
    calibrations = [layout.view_calibration(output, stem_of[i])
                    for i in members]
    made_from = calibrations + [layout.filtered_matches(output)]
    if solved.exists() and all(solved.stat().st_mtime_ns > c.stat().st_mtime_ns
                               for c in made_from):
        return solved
    group_dir = layout.group_dir(output, index)
    group_dir.mkdir(parents=True, exist_ok=True)

    scene = layout.group_scene(output, index)
    renumbered = _subset_scene(imported, members, scene, poses=calibrations)
    layout.group_pairs(output, index).write_text(
        ''.join(f'{renumbered[a]} {renumbered[b]}\n' for a, b in pairs))

    putative = layout.group_putative_matches(output, index)
    filtered = layout.group_filtered_matches(output, index)
    openmvg.compute_matches(scene, output=putative,
                            method='FASTCASCADEHASHINGL2',
                            pairs_file=layout.group_pairs(output, index))
    openmvg.geometric_filter(scene, matches=putative, output=filtered)
    openmvg.mvg_compute_known(scene, features_dir=layout.matches_dir(output),
                              matches=filtered, output=solved, direct=True,
                              residual_threshold=TIE_TRIANGULATION_PX)
    return solved


def _subset_scene(imported: Path, members: set, out: Path,
                  poses: Sequence[Path] = ()) -> Dict[int, int]:
    """``imported`` with only the views in ``members``, and only the
    intrinsics they reference -- re-registered with cereal if the one that
    registered their type was dropped (:mod:`pgs_recon.utils.sfm_json`).
    Returns each member's new view id, keyed by its id in ``imported``.

    The views are renumbered ``0..n-1``, in their original order, with each
    view's pose id following its view id. OpenMVG's pair-file reader refuses
    any id not below the scene's view count, so a group with a gap in its ids
    -- a view in the middle of the set that did not localize -- could not be
    matched at all: on PHerc118 Cr07, three of 35 views failed, the group's
    matching was refused, and the whole set was adjusted with no tie points.

    ``poses`` are one-view calibrations whose pose each member takes, matched
    by image filename; without them the scene has no extrinsics.
    """
    data = json.loads(Path(imported).read_text())
    data['views'] = sorted((v for v in data['views'] if v['key'] in members),
                           key=lambda v: v['key'])
    renumbered = {}
    for new, v in enumerate(data['views']):
        renumbered[v['key']] = new
        v['key'] = new
        d = v['value']['ptr_wrapper']['data']
        d['id_view'] = new
        d['id_pose'] = new
    used = {v['value']['ptr_wrapper']['data']['id_intrinsic']
            for v in data['views']}
    all_intrinsics = data.get('intrinsics', [])
    data['intrinsics'] = fix_polymorphic_registration(
        all_intrinsics, [i for i in all_intrinsics if i['key'] in used])
    if not data['intrinsics']:
        sys.exit(f'{imported} gives these views no intrinsic, and SfM needs '
                 f'one. Pass --camera with a starting K.')
    by_name = {}
    for calibration in poses:
        cal = json.loads(Path(calibration).read_text())
        name = cal['views'][0]['value']['ptr_wrapper']['data']['filename']
        by_name[Path(name).name] = cal['extrinsics'][0]['value']
    data['extrinsics'] = []
    for v in data['views']:
        d = v['value']['ptr_wrapper']['data']
        pose = by_name.get(Path(d['filename']).name)
        if pose is not None:
            data['extrinsics'].append({'key': d['id_pose'], 'value': pose})
    if poses and len(data['extrinsics']) != len(data['views']):
        raise ValueError(f'{out}: {len(data["views"])} views but '
                         f'{len(data["extrinsics"])} poses')
    data['structure'] = []
    data['control_points'] = []
    Path(out).write_text(json.dumps(data, indent=2))
    return renumbered


# --- Phase 3: per-view localization (Decision 2) ----------------------------


def describe_overhead(plate: PlateInputs, position_map: Path,
                      output: Path) -> Optional[Path]:
    """The overhead's features, described once for every view's prior.

    Describing the whole-plate overhead is the most expensive single step of a
    view, and the same for each. This is a cache, not a result: a view without
    it describes the overhead identically, so it is none of a view's inputs,
    and failing to make it costs time only -- ``None``, and each view
    describes for itself. The binary is one of its inputs because how it
    describes lives there.
    """
    target = layout.overhead_features(output)
    record = layout.inputs_record(target)
    try:
        inputs = {'overhead_image': manifest.fingerprint(plate.overhead.image),
                  'position_map': manifest.fingerprint(position_map),
                  'binary': manifest.fingerprint(
                      toolchain.resolve_exe(tools.BINARY))}
        reason = manifest.artifact_stale_reason((target,), record, inputs)
        if reason is None:
            logger.info(f'Overhead features current, reusing: {target}')
            return target
        logger.info(f'Describing the overhead once for every view ({reason}): '
                    f'{target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        tools.overhead_features(plate.overhead.image, position_map, target)
    except Exception as e:  # ToolFailed, or a missing binary
        logger.warning(f'Could not describe the overhead once ({e}); each '
                       f'view will describe it itself')
        return None
    manifest.record_artifact(record, inputs)
    return target


def _available_cpus() -> int:
    """CPUs this process may run on: a Slurm allocation, not the node."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS has no affinity
        return os.cpu_count() or 1


def _threads_per_job(opts: Options) -> Optional[int]:
    """Each concurrent view's share of ``--threads``, so ``--jobs`` views
    together use about what one view alone would. One job keeps
    ``--threads`` as given, unset included."""
    if opts.jobs <= 1:
        return opts.threads
    return max(1, (opts.threads or _available_cpus()) // opts.jobs)


def _run_each(jobs: Dict[str, Callable[[], None]], workers: int,
              finished: Callable[[str, Optional[BaseException]], None]) -> None:
    """Run each job, up to ``workers`` at once, and call ``finished(stem,
    error)`` as each ends -- ``error`` is ``None`` for a success.

    Threads, because every job is a subprocess and the GIL is released while
    it runs. ``finished`` always runs on *this* thread, so it may update and
    write the manifest without a lock: the jobs themselves touch nothing
    shared but the command log, which locks itself
    (:class:`toolchain.Recorder`).
    """
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(job): stem for stem, job in jobs.items()}
        for future in as_completed(futures):
            finished(futures[future], future.exception())


def localize_views(plate: PlateInputs, reference: Path, position_map: Path,
                   camera: Path, masks: Dict[str, Path], output: Path,
                   opts: Options, meta: Dict, meta_path: Path) -> List[str]:
    """Localize every view against the mesh alone, resuming where possible.

    One view failing does not stop the others (Decision 6: a view that fails
    is reported and not emitted). Returns the stems that succeeded.

    A view's mask is one of its inputs: no feature is taken under it, so a
    changed mask is a changed localization.

    A view :func:`localize_from_neighbors` localized is current against its
    neighbors' calibrations rather than the overhead, and only while none of
    those neighbors is localized again here. Otherwise it goes back through
    the overhead like any other view, and the neighbor phase picks it up
    again if that still fails.
    """
    def overhead_inputs(image: Path, mask: Optional[Path]) -> Dict:
        inputs = {'image': manifest.fingerprint(image),
                  'reference': manifest.fingerprint(reference),
                  'position_map': manifest.fingerprint(position_map),
                  'camera': manifest.fingerprint(camera)}
        if mask is not None:
            inputs['mask'] = manifest.fingerprint(mask)
        return inputs

    done = set()
    todo = {}
    seeded = {}
    for image in plate.images:
        stem = image.stem
        mask = masks.get(stem)
        record = meta['views'].get(stem)
        neighbors = (record or {}).get('prior_from')
        if neighbors:
            try:
                reason = manifest.stale_reason(record, _neighbor_inputs(
                    image, reference, camera, mask, neighbors, output))
            except OSError:  # a neighbor's calibration is gone
                reason = 'a neighbor it was localized from has no calibration'
            if reason is None:
                seeded[stem] = neighbors
                done.add(stem)
                continue
        inputs = overhead_inputs(image, mask)
        reason = manifest.stale_reason(None if neighbors else record, inputs)
        if reason is None:
            logger.info(f'{stem}: current, skipping')
            done.add(stem)
            continue
        if neighbors:
            reason = f'its neighbors\' poses changed ({reason})'
        todo[stem] = (image, mask, inputs, reason)
    # To a fixed point: a view placed from one placed from a view being
    # localized again is as stale as that one.
    requeued = True
    while requeued:
        requeued = False
        for stem, neighbors in list(seeded.items()):
            if not set(neighbors) & set(todo):
                continue
            requeued = True
            del seeded[stem]
            done.discard(stem)
            image = next(i for i in plate.images if i.stem == stem)
            mask = masks.get(stem)
            todo[stem] = (image, mask, overhead_inputs(image, mask),
                          'a neighbor it was localized from is being '
                          'localized again')
    for stem in seeded:
        logger.info(f'{stem}: current (from its neighbors\' poses), skipping')
    for stem, (image, mask, inputs, reason) in list(todo.items()):
        logger.info(f'{stem}: localizing ({reason})')
        layout.view_dir(output, stem).mkdir(parents=True, exist_ok=True)
        meta['views'][stem] = {'inputs': inputs, 'status': 'running'}
        todo[stem] = (image, mask)
    stems = [image.stem for image in plate.images]
    if not todo:
        return _in_plate_order(stems, done)
    manifest.write(meta_path, meta)

    # Only now, so a resume with every view current spends nothing on it.
    features = describe_overhead(plate, position_map, output)
    threads = _threads_per_job(opts)

    def localize(stem: str, image: Path, mask: Optional[Path]) -> None:
        tools.localize_view(
            image, reference,
            overhead_image=plate.overhead.image,
            overhead_calibration=plate.overhead.calibration,
            overhead_position_map=position_map,
            camera=camera,
            output_calibration=layout.view_calibration(output, stem),
            output_correspondences=layout.view_correspondences(output, stem),
            report=layout.view_report(output, stem),
            mask=mask,
            overhead_features=features,
            output_camera=layout.view_camera(output, stem),
            qa_render=layout.view_qa_render(output, stem),
            threads=threads,
            log=layout.view_log(output, stem))

    def finished(stem: str, error: Optional[BaseException]) -> None:
        record = meta['views'][stem]
        if error is None:
            record['status'] = 'done'
            done.add(stem)
            logger.info(f'{stem}: localized')
        elif isinstance(error, Exception):  # ToolFailed, or a missing binary
            record['status'] = 'failed'
            record['error'] = str(error)
            logger.error(f'{stem}: {error} -- see {layout.view_log(output, stem)}')
        # Not the last word when it found no prior: localize_from_neighbors
        # may still place it.
        else:  # KeyboardInterrupt and the like: stop the run
            raise error
        manifest.write(meta_path, meta)

    if opts.jobs > 1:
        logger.info(f'Localizing {len(todo)} views, {opts.jobs} at a time')
    _run_each({stem: (lambda stem=stem, image=image, mask=mask:
                      localize(stem, image, mask))
               for stem, (image, mask) in todo.items()},
              opts.jobs, finished)
    return _in_plate_order(stems, done)


def _neighbor_inputs(image: Path, reference: Path, camera: Path,
                      mask: Optional[Path], neighbors: Sequence[str],
                      output: Path) -> Dict:
    """What a view localized from its neighbors' poses is current against:
    the overhead is not among them, each neighbor's calibration is."""
    inputs = {'image': manifest.fingerprint(image),
              'reference': manifest.fingerprint(reference),
              'camera': manifest.fingerprint(camera)}
    if mask is not None:
        inputs['mask'] = manifest.fingerprint(mask)
    for n in neighbors:
        inputs[f'prior:{n}'] = manifest.fingerprint(
            layout.view_calibration(output, n))
    return inputs


def _found_no_prior(output: Path, stem: str) -> bool:
    """Whether ``stem``'s last localization failed for want of a prior, and
    so might succeed from somewhere else. Any other failure -- no
    correspondences at the prior, a solve that failed, a crash before the
    report -- would fail the same way from a neighbor's pose."""
    try:
        report = json.loads(layout.view_report(output, stem).read_text())
    except (OSError, ValueError):
        return False
    return report.get('status') == 'no-prior'


def localize_from_neighbors(plate: PlateInputs, reference: Path,
                             camera: Path, masks: Dict[str, Path],
                             pairs: Sequence[Tuple[str, str]],
                             localized: Sequence[str], output: Path,
                             opts: Options, meta: Dict,
                             meta_path: Path) -> List[str]:
    """Localize each view the overhead gave no prior from the poses of the
    localized views it matched instead (ADR 0013 Decision 2).

    The overhead is a whole-plate image at a coarser scale, and a view of a
    low-texture patch can fail to match it while still matching its
    neighbors -- on PHerc118 Cr04, x04y02 had 4-5 consistent matches against
    the overhead at every scale and a surviving pair with five neighbors.
    A neighbor that matched it overlaps it, so the mesh rendered at the
    neighbor's mesh-only pose is a reference the view can be matched
    against; the binary tries every neighbor and keeps the best resection,
    then refines exactly as from an overhead prior. What it emits is an
    ordinary mesh-anchored calibration, so the view enters the groups, the
    adjustment and QA like any other.

    Repeats while it makes progress, so a view whose only matched neighbors
    were themselves placed this way is reached too. A view is retried only
    when it has neighbors it was not yet tried with. Returns every localized
    stem, in the plate's order.
    """
    stems = [image.stem for image in plate.images]
    image_of = {image.stem: image for image in plate.images}
    localized = set(localized)
    tried: Dict[str, frozenset] = {}
    threads = _threads_per_job(opts)
    while True:
        near = groups_mod.neighbors(
            pairs, [s for s in stems if s in localized])
        todo = {}
        for stem in stems:
            neighbors = near.get(stem)
            if (stem in localized or not neighbors
                    or tried.get(stem) == frozenset(neighbors)
                    or not _found_no_prior(output, stem)):
                continue
            todo[stem] = neighbors
        if not todo:
            break
        for stem, neighbors in todo.items():
            tried[stem] = frozenset(neighbors)
            logger.info(f'{stem}: no prior from the overhead; localizing from '
                        f'the poses of {len(neighbors)} matched neighbors '
                        f'({", ".join(neighbors)})')
            meta['views'][stem] = {
                'inputs': _neighbor_inputs(image_of[stem], reference, camera,
                                            masks.get(stem), neighbors,
                                            output),
                'status': 'running', 'prior_from': list(neighbors)}
        manifest.write(meta_path, meta)

        def localize(stem: str) -> None:
            tools.localize_view(
                image_of[stem], reference,
                prior_calibrations=[layout.view_calibration(output, n)
                                    for n in todo[stem]],
                camera=camera,
                output_calibration=layout.view_calibration(output, stem),
                output_correspondences=layout.view_correspondences(output,
                                                                   stem),
                report=layout.view_report(output, stem),
                mask=masks.get(stem),
                output_camera=layout.view_camera(output, stem),
                qa_render=layout.view_qa_render(output, stem),
                threads=threads,
                log=layout.view_log(output, stem))

        def finished(stem: str, error: Optional[BaseException]) -> None:
            record = meta['views'][stem]
            if error is None:
                record['status'] = 'done'
                localized.add(stem)
                logger.info(f'{stem}: localized from its neighbors\' poses')
            elif isinstance(error, Exception):
                record['status'] = 'failed'
                record['error'] = str(error)
                logger.error(f'{stem}: not localized from its neighbors\' '
                             f'poses either: {error} -- see '
                             f'{layout.view_log(output, stem)}')
            else:
                raise error
            manifest.write(meta_path, meta)

        _run_each({stem: (lambda stem=stem: localize(stem)) for stem in todo},
                  opts.jobs, finished)

    missing = [s for s in stems if s not in localized]
    if missing:
        logger.warning(f'{len(missing)} of {len(stems)} views not localized, '
                       f'and so not textured: {", ".join(missing)}')
    return _in_plate_order(stems, localized)


def _in_plate_order(order: Sequence[str], chosen) -> List[str]:
    """``chosen``, in ``order``'s order: views finish in any order when they
    run side by side, and everything downstream reads them in the plate's."""
    return [stem for stem in order if stem in chosen]


# --- Phase 4: joint adjustment (Decision 4, 5) ------------------------------


def adjust_views(stems: Sequence[str], tie_scenes: Sequence[Path],
                 camera: Path, output: Path, opts: Options, meta: Dict,
                 meta_path: Path) -> None:
    """Adjust every localized view jointly -- unless nothing it reads changed.

    Its inputs are every view's mesh-only calibration and correspondences, the
    tie scenes, the starting camera, and the options that change the solve. A
    view re-localized for any reason changes its calibration's fingerprint, so
    the adjustment follows it.
    """
    if not stems:
        sys.exit('No view localized; nothing to adjust.')
    inputs = {'camera': manifest.fingerprint(camera),
              'options': {'path': 'options',
                          'fix_intrinsic': opts.fix_intrinsic,
                          'focal_sweep': opts.focal_sweep}}
    if opts.divergence_px is not None:
        # Only when given, so a run made before the option existed, resumed
        # without it, is still current.
        inputs['options']['divergence_px'] = opts.divergence_px
    if opts.tilt_max_deg is not None:
        inputs['options']['tilt_max_deg'] = opts.tilt_max_deg
    for s in stems:
        inputs[f'calibration:{s}'] = manifest.fingerprint(
            layout.view_calibration(output, s))
        inputs[f'correspondences:{s}'] = manifest.fingerprint(
            layout.view_correspondences(output, s))
    for i, scene in enumerate(tie_scenes):
        inputs[f'tie_scene:{i}'] = manifest.fingerprint(scene)
    reason = manifest.stale_reason(meta.get('joint'), inputs)
    if reason is None:
        logger.info('joint adjustment: current, skipping')
        return
    logger.info(f'joint adjustment: adjusting {len(stems)} views ({reason})')

    layout.joint_dir(output).mkdir(parents=True, exist_ok=True)
    meta['joint'] = {'inputs': inputs, 'status': 'running'}
    manifest.write(meta_path, meta)
    try:
        _run_adjust(stems, tie_scenes, camera, output, opts)
    except Exception:
        meta['joint']['status'] = 'failed'
        manifest.write(meta_path, meta)
        raise
    meta['joint']['status'] = 'done'
    _log_tilt_held(layout.joint_report(output))
    # Every deliverable calibration was just rewritten; texture_views sees that
    # through each one's fingerprint, so no texture needs invalidating here.
    manifest.write(meta_path, meta)


def _run_adjust(stems: Sequence[str], tie_scenes: Sequence[Path],
                camera: Path, output: Path, opts: Options) -> None:
    tools.adjust(
        calibrations=[layout.view_calibration(output, s) for s in stems],
        correspondences=[layout.view_correspondences(output, s) for s in stems],
        output_calibrations=[layout.view_adjusted_calibration(output, s)
                             for s in stems],
        output_scene=layout.joint_scene(output),
        output_camera=layout.joint_camera(output),
        report=layout.joint_report(output),
        tie_scenes=list(tie_scenes),
        camera=camera, fix_intrinsic=opts.fix_intrinsic,
        focal_sweep=opts.focal_sweep, divergence_px=opts.divergence_px,
        tilt_max_deg=opts.tilt_max_deg, threads=opts.threads)


def _log_tilt_held(report_path: Path) -> None:
    """Name the views adjust re-solved with their tilt held (Decision 5)."""
    if not report_path.is_file():
        return
    report = json.loads(report_path.read_text())
    held = [f'{Path(v["image"]).name} ({v["tilt_free_deg"]:.1f} deg)'
            for v in report.get('views', []) if v.get('tilt_held')]
    if held:
        logger.warning(f'joint adjustment: {len(held)} view(s) ended more '
                       f'than {report["tilt"]["max_deg"]} degrees from the '
                       f'set\'s median optical axis and were re-solved with '
                       f'it held there; look at their QA renders: '
                       + ', '.join(held))


def _qa_tilt_max_deg(output: Path) -> Optional[float]:
    """The tilt QA grades against: adjust's threshold, when adjust checked --
    that is, when the set is near-nadir. ``None`` reports tilt ungraded."""
    path = layout.joint_report(output)
    if not path.is_file():
        return None
    tilt = json.loads(path.read_text()).get('tilt') or {}
    return tilt.get('max_deg') if tilt.get('checked') else None


# --- Phase 5: QA (Decision 6) -------------------------------------------------


def qa_views(plate: PlateInputs, strategy: Strategy, reference: Path,
             stems: Sequence[str], output: Path, opts: Options, meta: Dict,
             meta_path: Path) -> None:
    """Measure every view's residual misregistration, and say what it found.

    Runs on the deliverable calibrations, so it measures what will be
    textured. Gates nothing in the run itself: a ``fail`` is logged as an error
    and recorded, and the views are still textured -- the QA renders and the
    report are what a person needs to decide, and withholding the textures
    would only hide what the report is about.

    A virtual overhead is left out: it is a render of ``reference``, so
    comparing with it only repeats the circular comparison.
    """
    inputs = {f'calibration:{s}': manifest.fingerprint(
        layout.view_adjusted_calibration(output, s)) for s in stems}
    inputs['mesh'] = manifest.fingerprint(plate.mesh)
    inputs['reference'] = manifest.fingerprint(reference)
    tilt_max_deg = _qa_tilt_max_deg(output)
    if tilt_max_deg is not None:
        # Only when graded, so a run made before the check, resumed, stays
        # current.
        inputs['tilt_max_deg'] = tilt_max_deg
    graded = (plate.overhead if strategy.prior is Prior.OVERHEAD else None)
    report_path = layout.qa_report(output)
    reason = manifest.stale_reason(meta.get('qa'), inputs)
    if reason is None:
        logger.info('QA: current, skipping')
    else:
        logger.info(f'QA: measuring {len(stems)} views ({reason})')
        report_path.parent.mkdir(parents=True, exist_ok=True)
        tools.qa([layout.view_adjusted_calibration(output, s) for s in stems],
                 plate.mesh, report_path,
                 overhead_calibration=graded.calibration if graded else None,
                 overhead_image=graded.image if graded else None,
                 reference_mesh=reference, tilt_max_deg=tilt_max_deg,
                 threads=opts.threads)
        meta['qa'] = {'inputs': inputs, 'status': 'done'}
        manifest.write(meta_path, meta)

    report = json.loads(report_path.read_text())
    meta['qa']['worst'] = report['worst']
    manifest.write(meta_path, meta)
    summary = (f'QA: {len(report["pairs"])} overlapping pairs, worst grade '
               f'{report["worst"]} (thresholds provisional)')
    flagged = [f'{s["source"]} -> {s["target"]}: {s["shift_px"]} px '
               f'({s["grade"]})'
               for s in report['pairs'] + report['overhead']
               if s['grade'] in ('review', 'fail')]
    flagged += [f'{t["view"]}: {t["deg"]:.1f} deg from the set\'s median '
                f'axis ({t["grade"]})'
                for t in report.get('tilt', [])
                if t.get('grade') in ('review', 'fail')]
    if report['worst'] == 'fail':
        logger.error(summary + '; look at the QA renders before using: '
                     + '; '.join(flagged))
    elif report['worst'] == 'review':
        logger.warning(summary + ': ' + '; '.join(flagged))
    else:
        logger.info(summary)


# --- Phase 6: texture each view (Decision 7) --------------------------------


def texture_views(plate: PlateInputs, stems: Sequence[str], output: Path,
                  meta: Dict, meta_path: Path, jobs: int = 1) -> None:
    """One projective-UV mesh per view, through ``pgs-retexture --calibration``,
    redone only for a view whose calibration, image or mesh changed.

    The deliverable texture is the hand-held image itself, so the mesh is the
    reconstruction's, not the IR reference. One view failing to texture does
    not stop the others. ``jobs`` views are textured at once.
    """
    by_stem = {p.stem: p for p in plate.images}
    todo = {}
    for stem in stems:
        calibration = layout.view_adjusted_calibration(output, stem)
        inputs = {'calibration': manifest.fingerprint(calibration),
                  'image': manifest.fingerprint(by_stem[stem]),
                  'mesh': manifest.fingerprint(plate.mesh)}
        record = meta['views'][stem]
        reason = manifest.stale_reason(record.get('texture'), inputs)
        if reason is None:
            logger.info(f'{stem}: texture current, skipping')
            continue
        logger.info(f'{stem}: texturing ({reason})')
        layout.view_textured_mesh(output, stem).parent.mkdir(parents=True,
                                                             exist_ok=True)
        record['texture'] = {'inputs': inputs, 'status': 'running'}
        todo[stem] = calibration
    if not todo:
        return
    manifest.write(meta_path, meta)

    def texture(stem: str, calibration: Path) -> None:
        run_tool(_retexture() + [
            '-i', by_stem[stem], '--calibration', calibration,
            '-r', plate.recon_dir, '--mesh', plate.mesh,
            '--output-mesh', layout.view_textured_mesh(output, stem),
            '--working-dir', layout.view_dir(output, stem)],
            log=layout.view_texture_log(output, stem))

    def finished(stem: str, error: Optional[BaseException]) -> None:
        record = meta['views'][stem]['texture']
        if error is None:
            record['status'] = 'done'
        elif isinstance(error, ToolFailed):
            record['status'] = 'failed'
            logger.error(f'{stem}: texturing failed: {error} -- see '
                         f'{layout.view_texture_log(output, stem)}')
        else:
            raise error
        manifest.write(meta_path, meta)

    _run_each({stem: (lambda stem=stem, calibration=calibration:
                      texture(stem, calibration))
               for stem, calibration in todo.items()},
              jobs, finished)


def texture_combined(plate: PlateInputs, stems: Sequence[str],
                     masks: Dict[str, Path], output: Path, opts: Options,
                     meta: Dict, meta_path: Path) -> None:
    """One mesh textured from every localized view at once, by OpenMVS.

    ``TextureMesh`` gives each face to the one view that sees it best and
    levels the brightness steps between views; it never averages two views, so
    a residual misregistration shows as a step at a seam rather than a ghost.
    Each view's mask, when the run has them, keeps those pixels out here too --
    without it the lens vignette's dark corners texture the plate's margins.

    Redone only when a calibration, an image, the mesh or a mask changed.
    Failing does not fail the run: the per-view meshes are already written.
    """
    if len(stems) < 2:
        logger.warning(f'Combined texture: {len(stems)} localized view(s), '
                       f'and it needs at least two; skipping')
        return
    by_stem = {p.stem: p for p in plate.images}
    calibrations = [layout.view_adjusted_calibration(output, s) for s in stems]
    inputs = {f'calibration:{s}': manifest.fingerprint(c)
              for s, c in zip(stems, calibrations)}
    inputs.update({f'image:{s}': manifest.fingerprint(by_stem[s])
                   for s in stems})
    inputs['mesh'] = manifest.fingerprint(plate.mesh)
    inputs.update({f'mask:{s}': manifest.fingerprint(masks[s])
                   for s in stems if s in masks})
    reason = manifest.stale_reason(meta.get('combined'), inputs)
    if reason is None:
        logger.info('Combined texture: current, skipping')
        return
    logger.info(f'Combined texture: {len(stems)} views ({reason})')
    meta['combined'] = {'inputs': inputs, 'status': 'running'}
    manifest.write(meta_path, meta)

    try:
        _texture_combined(plate, stems, calibrations, by_stem, masks, output,
                          opts)
    except (ToolFailed, OSError, ValueError) as e:
        meta['combined']['status'] = 'failed'
        logger.error(f'Combined texture failed: {e}')
    else:
        meta['combined']['status'] = 'done'
        logger.info(f'Combined texture: {layout.combined_mesh(output)}')
    manifest.write(meta_path, meta)


def _texture_combined(plate: PlateInputs, stems: Sequence[str],
                      calibrations: Sequence[Path], by_stem: Dict[str, Path],
                      masks: Dict[str, Path], output: Path,
                      opts: Options) -> None:
    sources = layout.combined_sources(output)
    # Undistortion reads pixels, so the scene reads 8-bit copies.
    names = [prepare_8bit_image(by_stem[s], sources).name for s in stems]
    sfm = layout.combined_sfm(output)
    sfm.write_text(json.dumps(combined.merge_calibrations(
        calibrations, names, sources.resolve()), indent=1))

    scene = layout.combined_scene(output)
    undistorted = layout.combined_undistorted(output)
    openmvg.mvg_to_mvs(sfm, scene=scene, images_dir=undistorted,
                       threads=opts.threads)
    masked = [(s, c, masks[s]) for s, c in zip(stems, calibrations)
              if s in masks]
    if masked:
        _write_undistorted_masks(masked, undistorted)

    # Staged as combined_input.ply, the binary PLY TextureMesh reads reliably.
    mesh = ensure_ply_mesh(plate.mesh, layout.combined_dir(output),
                           out_stem='combined')
    # Full resolution: on CR04 the atlas came out finer than the photos, so
    # downsampling would be the only real loss. Seam leveling as
    # pgs-retexture defaults it: global on, local off.
    openmvs.mvs_texture(scene, mesh=mesh, output=layout.combined_mesh(output),
                        export_type='obj', resolution_level=0,
                        global_seam_leveling=1, local_seam_leveling=0,
                        ignore_mask_label=MASKED if masked else None,
                        max_threads=opts.threads)


#: The value marking a masked pixel in ``--mask``: ``TextureMesh
#: --ignore-mask-label`` takes no texture from it.
MASKED = 0


def _write_undistorted_masks(views: Sequence[Tuple[str, Path, Path]],
                             undistorted: Path) -> None:
    """Each view's mask, undistorted with its K, beside that view's
    undistorted image -- where ``TextureMesh`` looks for it
    (``<stem>.mask.png``). ``views`` is (stem, calibration, mask) triples.

    The mask is drawn on the original image, but OpenMVS reads the undistorted
    one. The border undistortion leaves empty comes out masked too, which is
    what ``TextureMesh`` would otherwise have estimated for itself.
    """
    # OpenCV only when asked for: the rest of the planner runs without it.
    import cv2
    from pgs_recon.viewset.field import undistort
    for stem, calibration, mask in views:
        warped = undistort(calibration, mask)
        binary = ((warped > 127) * 255).astype('uint8')
        target = undistorted / f'{stem}.mask.png'
        if not cv2.imwrite(str(target), binary):
            raise OSError(f'cannot write {target}')


# --- Helpers ----------------------------------------------------------------


def _retexture() -> list:
    """``pgs-retexture``'s argv prefix, run by this interpreter so it is the
    same install's, wherever the console scripts went."""
    return [sys.executable, '-m', 'pgs_recon.apps.retexture']


def _common_dir(images: Sequence[Path]) -> Path:
    """The one directory the set lives in -- OpenMVG imports a directory."""
    dirs = {p.parent for p in images}
    if len(dirs) != 1:
        raise ValueError(f'hand-held images span {len(dirs)} directories; '
                         f'OpenMVG imports one')
    return dirs.pop()


def _view_files(sfm_json: Path) -> Dict[int, str]:
    """View id -> image filename, from an OpenMVG ``sfm_data.json``."""
    data = json.loads(Path(sfm_json).read_text())
    return {v['key']: v['value']['ptr_wrapper']['data']['filename']
            for v in data['views']}
