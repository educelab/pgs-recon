"""``pgs-localize`` and ``pgs-localize-joint`` against a scene with a known answer.

The only tests here that run the localization binaries end to end. The scene is
a textured plane (:mod:`synthetic_scene`) viewed from known poses, so what is
checked is the *answer* -- the recovered pose against the truth -- and not
merely that the tools exit 0.

What each class guards:

- :class:`TestPgsLocalize` -- render-and-match recovers a pose it was given a
  wrong prior for, and a fixed ``--seed`` makes a run byte-for-byte
  repeatable. The second is what makes an A/B against a refactor meaningful
  (it is how ``localize_core``'s extraction was shown to change nothing).
- :class:`TestLocalizeJoint` -- ADR 0013's per-view path: the overhead position
  map agrees with the plane, and a hand-held view is localized with **no
  prior pose** at all, through the overhead image.
- :class:`TestAdjust` -- the joint adjustment recovers the true K and lens
  distortion from views localized with a wrong one, says the focal is
  observable when the views' tilts make it so, uses tie points from a scene in
  a foreign frame, and leaves a fixed K alone.
- :class:`TestAdjustUntilted` -- the control: views with no tilt do not
  determine the focal, and the adjustment must say so, hold the focal and
  principal point, and emit only the distortion it could measure. Without the
  check this guards, the solve walks every camera hundreds of units away while
  its residuals *improve*.
- :class:`TestPipeline` -- ``pgs-localize-set`` end to end on that plate: every
  phase, from the position map through the groups' tie points and the joint
  adjustment to one textured mesh per view, and a second run that redoes
  nothing.
- :class:`TestSceneConventions` -- the scene's own renderer and projection
  agree, so a failure above is the tool's and not the fixture's.

Binaries are found the way the pipeline finds them (``toolchain``), so in the
published image this tests the installed tools. Images older than
``pgs-localize-joint`` do not carry it, and its tests skip there.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Tuple

try:
    import cv2
    import numpy as np

    import synthetic_scene as scene
except ImportError:  # pragma: no cover - environment-dependent
    cv2 = np = scene = None

from pgs_recon import toolchain
from pgs_recon.toolchain import ToolNotFound


def binary(name: str) -> Path:
    try:
        return toolchain.resolve_exe(name)
    except ToolNotFound as e:
        raise unittest.SkipTest(str(e))


def run(argv) -> subprocess.CompletedProcess:
    result = subprocess.run([str(a) for a in argv], capture_output=True,
                            text=True)
    if result.returncode != 0:
        raise AssertionError(f'{Path(argv[0]).name} exited '
                             f'{result.returncode}:\n{result.stdout[-3000:]}'
                             f'\n{result.stderr[-3000:]}')
    return result


def make_overhead(d: Path, mesh: Path, texture, localize: Path,
                  joint: Path) -> 'scene.View':
    """The overhead: the whole plate, straight down, localized with
    pgs-localize as a real one is (ADR 0011), and its position map."""
    overhead = scene.View(R=scene.DOWN, C=np.array([0.0, 0.0, 150.0]),
                          f=1700.0, cx=600.0, cy=600.0, width=1200,
                          height=1200)
    cv2.imwrite(str(d / 'overhead.png'), scene.render(overhead, texture,
                                                      seed=3))
    (d / 'overhead_prior.cam').write_text(
        scene.camera_file(scene.nudged(overhead)))
    run([localize, '--image', d / 'overhead.png', '--mesh', mesh,
         '--camera', d / 'overhead_prior.cam', '--seed', 1, '--threads', 2,
         '--output-calibration', d / 'overhead_calibration.json'])
    run([joint, 'position-map',
         '--calibration', d / 'overhead_calibration.json',
         '--mesh', mesh, '--output', d / 'position.npy', '--threads', 2])
    return overhead


def localize_view(joint: Path, d: Path, mesh: Path, image: Path,
                  camera: Path, out: Path, seed: int = 3,
                  extra: tuple = ()) -> Path:
    """``pgs-localize-joint view`` with the fixture's overhead."""
    out.mkdir(parents=True, exist_ok=True)
    run([joint, 'view', '--image', image, '--mesh', mesh,
         '--overhead-image', d / 'overhead.png',
         '--overhead-calibration', d / 'overhead_calibration.json',
         '--overhead-position-map', d / 'position.npy',
         '--camera', camera,
         '--output-calibration', out / 'cal.json',
         '--output-correspondences', out / 'corr.npy',
         '--output-camera', out / 'cam.txt', '--qa-render', out / 'qa.png',
         '--report', out / 'report.json', '--seed', seed, '--threads', 2,
         *extra])
    return out


def calibration_center(path: Path) -> 'np.ndarray':
    data = json.loads(Path(path).read_text())
    return np.array(data['extrinsics'][0]['value']['center'])


def requires_scene(cls):
    if scene is None:
        return unittest.skip('needs numpy and cv2')(cls)
    return cls


@requires_scene
class TestPgsLocalize(unittest.TestCase):
    """Render-and-match from a deliberately wrong prior."""

    @classmethod
    def setUpClass(cls):
        cls.exe = binary('pgs-localize')
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        texture = scene.make_texture()
        cls.mesh = scene.write_plane(cls.dir, texture)
        cls.truth = scene.View(
            R=scene.rot_x(6.0) @ scene.rot_z(12.0) @ scene.DOWN,
            C=np.array([3.0, -2.0, 150.0]), f=2000.0, cx=507.3, cy=371.9,
            width=1000, height=750)
        cv2.imwrite(str(cls.dir / 'query.png'), scene.render(cls.truth, texture))
        (cls.dir / 'prior.cam').write_text(
            scene.camera_file(scene.nudged(cls.truth)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def localize(self, tag: str) -> Path:
        out = self.dir / tag
        out.mkdir()
        run([self.exe, '--image', self.dir / 'query.png', '--mesh', self.mesh,
             '--camera', self.dir / 'prior.cam', '--seed', 42,
             '--threads', 2,
             '--output-calibration', out / 'cal.json',
             '--output-camera', out / 'cam.txt',
             '--report', out / 'report.json'])
        return out

    def test_recovers_the_true_pose(self):
        report = json.loads((self.localize('pose') / 'report.json').read_text())
        center = np.array(report['pose']['center_cm'])
        self.assertLess(np.linalg.norm(center - self.truth.C), 0.1,
                        f'solved {center}, truth {self.truth.C}')
        self.assertLess(report['heldout']['rms_px'], 1.0)
        self.assertEqual(report['gates']['worst'], 'pass')

    def test_a_seeded_run_is_repeatable_byte_for_byte(self):
        a, b = self.localize('a'), self.localize('b')
        for name in ('cal.json', 'cam.txt', 'report.json'):
            self.assertEqual((a / name).read_bytes(), (b / name).read_bytes(),
                             f'{name} differs between two seeded runs')


@requires_scene
class TestLocalizeJoint(unittest.TestCase):
    """ADR 0013's per-view path, overhead prior and all."""

    @classmethod
    def setUpClass(cls):
        cls.joint = binary('pgs-localize-joint')
        cls.localize = binary('pgs-localize')
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.dir = Path(cls.tmp.name)
        texture = cls.texture = scene.make_texture()
        cls.mesh = scene.write_plane(d, texture)
        cls.overhead = make_overhead(d, cls.mesh, texture, cls.localize,
                                     cls.joint)

        # The hand-held view: closer, tilted, rotated, a patch of the plate.
        cls.handheld = scene.View(
            R=scene.rot_x(8.0) @ scene.rot_z(-25.0) @ scene.DOWN,
            C=np.array([8.0, 5.0, 60.0]), f=1600.0, cx=403.0, cy=297.0,
            width=800, height=600)
        cv2.imwrite(str(d / 'handheld.png'), scene.render(cls.handheld, texture,
                                                          gamma=1.2, seed=5))
        # K only: the view gets no prior pose from anywhere but the overhead.
        (d / 'handheld.cam').write_text(
            scene.camera_file(cls.handheld, with_pose=False))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_position_map_is_the_plane(self):
        pos = np.load(self.dir / 'position.npy')
        self.assertEqual(pos.shape, (1200, 1200, 3))
        self.assertEqual(pos.dtype, np.float32)
        hit = np.isfinite(pos[..., 0])
        self.assertGreater(hit.mean(), 0.8)
        self.assertLess(np.abs(pos[hit][:, 2]).max(), 1e-3, 'off the plane')
        # Against the true overhead: the solved one is within a fraction of a
        # unit of it, so pixel for pixel the two maps agree to about that.
        truth = scene.plane_points(self.overhead)
        both = hit & np.isfinite(truth[..., 0])
        err = np.linalg.norm(pos[both][:, :2] - truth[both][:, :2], axis=1)
        self.assertLess(np.median(err), 0.1)

    def test_an_untextured_mesh_renders_no_overhead_image(self):
        # The mesh without its .mtl and texture beside it: the position map
        # would be right, the image black, and every view would then fail its
        # prior as if its own matching had.
        bare = self.dir / 'bare'
        bare.mkdir(exist_ok=True)
        (bare / self.mesh.name).write_bytes(self.mesh.read_bytes())
        with self.assertRaisesRegex(AssertionError, 'no usable texture'):
            run([self.joint, 'position-map',
                 '--calibration', self.dir / 'overhead_calibration.json',
                 '--mesh', bare / self.mesh.name,
                 '--output', bare / 'position.npy',
                 '--output-image', bare / 'overhead.png', '--threads', 2])
        self.assertFalse((bare / 'overhead.png').exists())

    def test_a_blank_overhead_is_refused(self):
        blank = self.dir / 'blank'
        blank.mkdir(exist_ok=True)
        cv2.imwrite(str(blank / 'overhead.png'),
                    np.zeros((1200, 1200), np.uint8))
        with self.assertRaisesRegex(AssertionError, 'is it blank'):
            run([self.joint, 'overhead-features',
                 '--overhead-image', blank / 'overhead.png',
                 '--overhead-position-map', self.dir / 'position.npy',
                 '--output', blank / 'features.npy'])
        self.assertFalse((blank / 'features.npy').exists(),
                         'an empty table would be reused as current')
        with self.assertRaisesRegex(AssertionError, 'is it blank'):
            run([self.joint, 'view', '--image', self.dir / 'handheld.png',
                 '--mesh', self.mesh,
                 '--overhead-image', blank / 'overhead.png',
                 '--overhead-calibration',
                 self.dir / 'overhead_calibration.json',
                 '--overhead-position-map', self.dir / 'position.npy',
                 '--camera', self.dir / 'handheld.cam',
                 '--output-calibration', blank / 'cal.json',
                 '--output-correspondences', blank / 'corr.npy',
                 '--report', blank / 'report.json', '--threads', 2])

    def test_view_with_the_overheads_saved_features_is_the_same_view(self):
        features = self.dir / 'overhead_features.npy'
        run([self.joint, 'overhead-features',
             '--overhead-image', self.dir / 'overhead.png',
             '--overhead-position-map', self.dir / 'position.npy',
             '--output', features])
        table = np.load(features)
        self.assertEqual((table.ndim, table.shape[1], table.dtype),
                         (2, 132, np.float32))
        plain = localize_view(self.joint, self.dir, self.mesh,
                              self.dir / 'handheld.png',
                              self.dir / 'handheld.cam', self.dir / 'plain')
        cached = localize_view(self.joint, self.dir, self.mesh,
                               self.dir / 'handheld.png',
                               self.dir / 'handheld.cam', self.dir / 'cached',
                               extra=['--overhead-features', features])
        for name in ('cal.json', 'corr.npy', 'report.json'):
            self.assertEqual((plain / name).read_bytes(),
                             (cached / name).read_bytes(),
                             f'{name} differs with the saved features')

        # Another overhead's features are refused, not matched against.
        table[:, 0] += 1e5
        np.save(self.dir / 'other_features.npy', table)
        with self.assertRaisesRegex(AssertionError, 'another overhead'):
            localize_view(self.joint, self.dir, self.mesh,
                          self.dir / 'handheld.png', self.dir / 'handheld.cam',
                          self.dir / 'other',
                          extra=['--overhead-features',
                                 self.dir / 'other_features.npy'])

    def test_view_localizes_with_no_prior_pose(self):
        d = localize_view(self.joint, self.dir, self.mesh,
                          self.dir / 'handheld.png', self.dir / 'handheld.cam',
                          self.dir / 'view')
        report = json.loads((d / 'report.json').read_text())
        self.assertEqual(report['status'], 'done')

        center = np.array(report['pose']['center'])
        self.assertLess(np.linalg.norm(center - self.handheld.C), 0.2,
                        f'solved {center}, truth {self.handheld.C}')
        self.assertTrue(report['heldout']['ok'])
        self.assertLess(report['heldout']['rms_px'], 1.5)

        # The correspondences: the inliers, in the full-resolution query's
        # pixels, lifted onto the plane -- so they reproject through the TRUE
        # camera to where they were found.
        corr = np.load(d / 'corr.npy')
        self.assertEqual(corr.shape, (report['solve']['n_inliers'], 5))
        X = corr[:, 2:]
        self.assertLess(np.abs(X[:, 2]).max(), 1e-3)
        cam = (X - self.handheld.C) @ self.handheld.R.T
        uv = self.handheld.f * cam[:, :2] / cam[:, 2:] + [self.handheld.cx,
                                                          self.handheld.cy]
        self.assertLess(np.median(np.linalg.norm(uv - corr[:, :2], axis=1)),
                        1.0)

        for name in ('cal.json', 'cam.txt', 'qa.png', 'qa_diff.png'):
            self.assertTrue((d / name).is_file(), name)


    def view_from_poses(self, out: Path, *calibrations: Path) -> Path:
        """``view`` with --prior-calibration and no overhead at all."""
        out.mkdir(parents=True, exist_ok=True)
        argv = [self.joint, 'view', '--image', self.dir / 'handheld.png',
                '--mesh', self.mesh, '--camera', self.dir / 'handheld.cam',
                '--output-calibration', out / 'cal.json',
                '--output-correspondences', out / 'corr.npy',
                '--report', out / 'report.json', '--seed', 3, '--threads', 2]
        for c in calibrations:
            argv += ['--prior-calibration', c]
        run(argv)
        return out

    def neighbor_poses(self) -> Tuple[Path, Path]:
        """A matched neighbor's calibration, and a pose off the plate.

        The neighbor is a second view overlapping the hand-held one by about
        half, tilted and turned differently, placed through the overhead.
        Made once, by whichever test asks first.
        """
        n = self.dir / 'neighbor'
        far = self.dir / 'far.json'
        if not far.exists():
            neighbor = scene.View(
                R=scene.rot_x(-5.0) @ scene.rot_z(-10.0) @ scene.DOWN,
                C=np.array([22.0, 9.0, 60.0]), f=1600.0, cx=403.0, cy=297.0,
                width=800, height=600)
            cv2.imwrite(str(self.dir / 'neighbor.png'),
                        scene.render(neighbor, self.texture, gamma=1.2,
                                     seed=9))
            localize_view(self.joint, self.dir, self.mesh,
                          self.dir / 'neighbor.png',
                          self.dir / 'handheld.cam', n)
            # Off the plate: the render there is empty and places nothing.
            data = json.loads((n / 'cal.json').read_text())
            data['extrinsics'][0]['value']['center'][0] += 500.0
            far.write_text(json.dumps(data))
        return n / 'cal.json', far

    def test_view_localizes_from_a_neighbors_pose(self):
        near, far = self.neighbor_poses()
        d = self.view_from_poses(self.dir / 'from_neighbor', far, near)
        report = json.loads((d / 'report.json').read_text())
        self.assertEqual(report['status'], 'done')
        self.assertEqual(report['prior']['source'], 'calibration')
        self.assertNotIn('overhead_image', report)
        # Every pose is tried; the one that overlaps is the prior.
        ladder = {t['calibration']: t['resection_inliers']
                  for t in report['prior']['ladder']}
        self.assertEqual(ladder[str(far)], 0)
        self.assertGreater(ladder[str(near)], 0)

        center = np.array(report['pose']['center'])
        self.assertLess(np.linalg.norm(center - self.handheld.C), 0.2,
                        f'solved {center}, truth {self.handheld.C}')
        self.assertTrue(report['heldout']['ok'])
        self.assertLess(report['heldout']['rms_px'], 1.5)

    def test_a_pose_that_overlaps_nothing_gives_no_prior(self):
        _, far = self.neighbor_poses()
        with self.assertRaisesRegex(AssertionError, 'exited 5'):
            self.view_from_poses(self.dir / 'from_far', far)
        report = json.loads(
            (self.dir / 'from_far' / 'report.json').read_text())
        self.assertEqual(report['status'], 'no-prior')

    def test_view_without_overhead_or_poses_is_refused(self):
        with self.assertRaisesRegex(AssertionError,
                                    'required without --prior-calibration'):
            self.view_from_poses(self.dir / 'from_nothing')


class _AdjustFixture(unittest.TestCase):
    """Four hand-held views of one distorted camera, localized with a wrong K.

    Subclasses choose the views' rotations (:attr:`POSES`). No tests of its
    own, so unittest never sets it up for itself.
    """

    #: The camera the views were taken with.
    TRUE_K = dict(f=1600.0, cx=403.0, cy=297.0, k=(-0.05, 0.0, 0.0))
    #: The K they are localized with: focal 5% long, principal point off,
    #: distortion unknown -- what an EXIF focal and an image center give.
    START = dict(f=1680.0, cx=411.0, cy=290.0, k=(0.0, 0.0, 0.0))

    @classmethod
    def setUpClass(cls):
        cls.joint = binary('pgs-localize-joint')
        cls.localize = binary('pgs-localize')
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.dir = Path(cls.tmp.name)
        texture = scene.make_texture()
        cls.mesh = scene.write_plane(d, texture)
        make_overhead(d, cls.mesh, texture, cls.localize, cls.joint)

        poses = cls.POSES()
        k = cls.TRUE_K
        cls.views = [scene.View(R=R @ scene.DOWN, C=np.array(C), f=k['f'],
                                cx=k['cx'], cy=k['cy'], width=800, height=600,
                                k=k['k']) for R, C in poses]
        s = cls.START
        start = cls.views[0]._replace(f=s['f'], cx=s['cx'], cy=s['cy'],
                                      k=s['k'])
        cls.start_cam = d / 'start.cam'
        cls.start_cam.write_text(scene.camera_file(start, with_pose=False))

        cls.names = [f'handheld_{i}.png' for i in range(len(cls.views))]
        cls.localized = []
        for i, (view, name) in enumerate(zip(cls.views, cls.names)):
            cv2.imwrite(str(d / name), scene.render(view, texture, gamma=1.2,
                                                    seed=20 + i))
            cls.localized.append(localize_view(
                cls.joint, d, cls.mesh, d / name, cls.start_cam,
                d / f'view_{i}', seed=i + 1))

        # A group solve's tracks: points on the plane where the views overlap.
        g = np.linspace(-5.0, 25.0, 31)
        pts = np.array([(x, y, 0.0) for x in g for y in g])
        (d / 'tie_scene.json').write_text(json.dumps(
            scene.tie_scene(cls.views, cls.names, pts)))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def adjust(self, tag: str, *extra) -> dict:
        out = self.dir / tag
        out.mkdir()
        argv = [self.joint, 'adjust']
        for i, v in enumerate(self.localized):
            argv += ['--calibration', v / 'cal.json',
                     '--correspondences', v / 'corr.npy',
                     '--output-calibration', out / f'cal_{i}.json']
        argv += ['--output-scene', out / 'scene.json',
                 '--output-camera', out / 'camera.txt',
                 '--report', out / 'report.json', '--threads', 2, *extra]
        run(argv)
        self.out = out
        return json.loads((out / 'report.json').read_text())



@requires_scene
class TestAdjust(_AdjustFixture):
    """Views tilted about different axes: what makes the focal observable on a
    plane (Zhang's calibration, ADR 0013 Decision 4)."""

    @staticmethod
    def POSES():
        return [
            (scene.rot_x(10) @ scene.rot_z(-25), (8.0, 5.0, 60.0)),
            (scene.rot_y(-12) @ scene.rot_z(15), (14.0, 1.0, 62.0)),
            (scene.rot_x(-14) @ scene.rot_y(6) @ scene.rot_z(40),
             (9.0, 10.0, 58.0)),
            (scene.rot_y(15), (3.0, 3.0, 61.0)),
        ]

    def assert_recovers_k(self, report):
        k = report['intrinsic']['adjusted']
        self.assertAlmostEqual(k['f'] / self.TRUE_K['f'], 1.0, delta=0.005,
                               msg=f'focal {k["f"]}')
        self.assertLess(abs(k['cx'] - self.TRUE_K['cx']), 4.0)
        self.assertLess(abs(k['cy'] - self.TRUE_K['cy']), 4.0)
        self.assertAlmostEqual(k['k'][0], self.TRUE_K['k'][0], delta=0.01,
                               msg=f'k1 {k["k"][0]}')

    def test_recovers_k_and_distortion_from_anchors_alone(self):
        report = self.adjust('anchors')
        self.assert_recovers_k(report)
        self.assertTrue(report['focal_curve']['observable'])
        self.assertEqual(report['divergent'], 0)
        self.assertEqual(report['ties']['used'], 0)
        # Tilted on purpose, which is what made the focal observable: the tilt
        # check is for near-nadir sets and does not run.
        self.assertFalse(report['tilt']['checked'])
        self.assertNotIn('tilt_held', report['views'][0])
        # Every view ends nearer the truth than its mesh-only solve, which had
        # the wrong K to work with.
        for i, view in enumerate(self.views):
            before = np.linalg.norm(
                calibration_center(self.localized[i] / 'cal.json') - view.C)
            after = np.linalg.norm(
                calibration_center(self.out / f'cal_{i}.json') - view.C)
            self.assertLess(after, before, f'view {i}: {after} >= {before}')
            self.assertLess(after, 0.3, f'view {i}')

    def test_ties_from_a_foreign_frame_are_retriangulated(self):
        report = self.adjust('ties', '--tie-scene', self.dir / 'tie_scene.json')
        self.assertGreater(report['ties']['used'], 100)
        self.assert_recovers_k(report)
        self.assertEqual(report['divergent'], 0)
        # The adjusted ties are on the plane: they were re-triangulated into
        # the mesh's frame, not taken from the scene's scaled, shifted one.
        sfm = json.loads((self.out / 'scene.json').read_text())
        z = np.array([s['value']['X'][2] for s in sfm['structure']])
        self.assertGreater(len(z), 100)
        self.assertLess(np.abs(z).max(), 0.5)

    def test_fixed_intrinsic_is_left_alone(self):
        report = self.adjust('fixed', '--camera', self.start_cam,
                             '--fix-intrinsic')
        k = report['intrinsic']['adjusted']
        self.assertEqual(k['f'], self.START['f'])
        self.assertEqual((k['cx'], k['cy']),
                         (self.START['cx'], self.START['cy']))

@requires_scene
class TestAdjustUntilted(_AdjustFixture):
    """Every view straight down, rotated only about its own axis: a wrong
    focal is absorbed into standoff exactly (ADR 0011), so nothing determines
    it."""

    @staticmethod
    def POSES():
        return [(scene.rot_z(a), (x, y, 60.0)) for a, x, y in
                ((-25, 8.0, 5.0), (15, 14.0, 1.0), (40, 9.0, 10.0),
                 (0, 3.0, 3.0))]

    def test_unobservable_focal_emits_only_what_was_measured(self):
        report = self.adjust('flat')
        self.assertFalse(report['focal_curve']['observable'])
        # Focal and principal point stay where they started; distortion, which
        # needs no tilt, is still measured.
        self.assertEqual(report['intrinsic_emitted'], 'distortion')
        camera = dict(line.split(None, 1) for line in
                      (self.out / 'camera.txt').read_text().splitlines())
        self.assertEqual(float(camera['fx']), self.START['f'])
        self.assertEqual((float(camera['cx']), float(camera['cy'])),
                         (self.START['cx'], self.START['cy']))
        # k1 in the held focal's normalized coordinates: the true k1 scaled by
        # (1680 / 1600)^2, since a focal 5% long shrinks every radius by it.
        scaled = self.TRUE_K['k'][0] * (self.START['f'] / self.TRUE_K['f']) ** 2
        self.assertAlmostEqual(float(camera['k1']), scaled, delta=0.01)
        # And no camera walks along the focal/standoff degeneracy.
        for i, view in enumerate(report['views']):
            self.assertEqual(view['emitted'], 'joint', f'view {i}')
            self.assertLess(view['center_shift'], 1.0, f'view {i}')
        # Near-nadir, so the tilt check runs, and nothing is far enough off
        # the set's median axis for it to hold.
        self.assertTrue(report['tilt']['checked'])
        self.assertEqual(report['tilt']['held'], 0)
        for i, view in enumerate(report['views']):
            self.assertLess(view['tilt_deg'], 3.0, f'view {i}')

    def test_a_tilt_outlier_is_held_at_the_median_axis(self):
        # The views agree to within noise, so a threshold below it makes
        # outliers of them: what is tested is what holding does.
        report = self.adjust('tilt', '--tilt-max-deg', 1e-4)
        held = [v for v in report['views'] if v['tilt_held']]
        self.assertGreater(len(held), 0)
        self.assertEqual(report['tilt']['held'], len(held))
        for view in held:
            self.assertGreater(view['tilt_free_deg'], 1e-4)
            # Held, not pinned: a few hundredths of a degree against a
            # 3 degree threshold.
            self.assertLess(view['tilt_deg'], 0.05)
            self.assertEqual(view['emitted'], 'joint')
            self.assertFalse(view['divergent'])
            # Holding the axis does not cost the view its fit.
            self.assertLess(view['joint_rms_px'], 1.0)

    def test_a_far_starting_focal_keeps_the_ties(self):
        # The views were solved at 1680. Held at three times that, a pose taken
        # as it stands puts each camera a third of the way to where that focal
        # needs it, its tracks triangulate apart, and the first cut kept none of
        # them (PHerc118 Cr07, 5080 -> 45000). Each camera is moved back along
        # its axis first, so the ties survive and the views end at the standoff
        # the held focal implies.
        far = self.views[0]._replace(f=3 * self.START['f'], cx=self.START['cx'],
                                     cy=self.START['cy'], k=(0.0, 0.0, 0.0))
        cam = self.dir / 'far.cam'
        cam.write_text(scene.camera_file(far, with_pose=False))
        report = self.adjust('far', '--camera', cam, '--fix-intrinsic',
                             '--divergence-px', 1000,
                             '--tie-scene', self.dir / 'tie_scene.json')
        self.assertGreater(report['ties']['first_cut']['used'], 100)
        self.assertGreater(report['ties']['used'], 100)
        for i, view in enumerate(self.views):
            height = calibration_center(self.out / f'cal_{i}.json')[2]
            self.assertAlmostEqual(height / view.C[2],
                                   3 * self.START['f'] / self.TRUE_K['f'],
                                   delta=0.1, msg=f'view {i}')


@requires_scene
class TestPipeline(_AdjustFixture):
    """``pgs-localize-set`` from the command line, twice."""

    POSES = TestAdjust.POSES

    @classmethod
    def setUpClass(cls):
        try:
            import configargparse  # noqa: F401
        except ImportError:
            raise unittest.SkipTest('needs configargparse')
        super().setUpClass()
        d = cls.dir
        images = d / 'handheld'
        images.mkdir()
        for name in cls.names:
            shutil.copy(d / name, images / name)
        recon = d / 'recon'
        recon.mkdir()
        (recon / 'pgs-recon.json').write_text('{"stages": {}, "commands": {}}')
        cls.set_dir = d / 'set'
        argv = [sys.executable, '-m', 'pgs_recon.viewset.cli',
                '--recon-dir', recon, '--images', images,
                '--output', cls.set_dir, '--mesh', cls.mesh,
                '--ir-reference-mesh', cls.mesh,
                '--overhead-calibration', d / 'overhead_calibration.json',
                '--overhead-image', d / 'overhead.png',
                '--camera', cls.start_cam, '--threads', 2,
                '--path', toolchain.effective_prefix()]
        cls.first = run(argv)
        cls.second = run(argv)
        cls.meta = json.loads((cls.set_dir / 'pgs-localize-set.json')
                              .read_text())

    def test_every_view_is_localized(self):
        views = self.meta['views']
        self.assertEqual(sorted(views), sorted(Path(n).stem
                                               for n in self.names))
        for stem, record in views.items():
            self.assertEqual(record['status'], 'done', stem)

    def test_the_overlapping_views_are_one_group_and_it_solves(self):
        self.assertEqual(len(self.meta['groups']['groups']), 1)
        self.assertEqual(len(self.meta['groups']['groups'][0]), 4)
        self.assertEqual(len(self.meta['groups']['solved']), 1)
        report = json.loads((self.set_dir / 'joint' / 'report.json')
                            .read_text())
        self.assertGreater(report['ties']['used'], 0)

    def test_the_shared_k_is_recovered(self):
        report = json.loads((self.set_dir / 'joint' / 'report.json')
                            .read_text())
        self.assertEqual(report['intrinsic_emitted'], 'adjusted')
        k = report['intrinsic']['adjusted']
        self.assertAlmostEqual(k['f'] / self.TRUE_K['f'], 1.0, delta=0.005)
        self.assertAlmostEqual(k['k'][0], self.TRUE_K['k'][0], delta=0.01)

    def test_each_view_textures_the_mesh(self):
        for name in self.names:
            stem = Path(name).stem
            obj = self.set_dir / 'views' / stem / 'textured' / f'{stem}.obj'
            self.assertTrue(obj.is_file(), obj)
            self.assertIn('vt ', obj.read_text())

    def test_a_second_run_redoes_nothing(self):
        log = self.second.stdout + self.second.stderr
        for name in self.names:
            stem = Path(name).stem
            self.assertIn(f'{stem}: current, skipping', log)
            self.assertIn(f'{stem}: texture current, skipping', log)
        self.assertIn('joint adjustment: current, skipping', log)
        self.assertIn('QA: current, skipping', log)
        for word in ('localizing', 'adjusting', 'texturing', 'measuring'):
            self.assertNotIn(word, log)

    def test_the_manifest_records_every_phase(self):
        commands = ' '.join(self.meta['commands'].values())
        for marker in ('position-map', ' view ', ' adjust ',
                       'openMVG_main_ComputeStructureFromKnownPoses ',
                       'pgs_recon.apps.retexture'):
            self.assertIn(marker, commands)
        self.assertEqual(self.meta['joint']['status'], 'done')
        for stem, record in self.meta['views'].items():
            self.assertEqual(record['texture']['status'], 'done', stem)

    def test_qa_passes_correct_calibrations(self):
        report = json.loads((self.set_dir / 'qa' / 'report.json').read_text())
        self.assertEqual(report['worst'], 'pass')
        graded = [s for s in report['pairs'] if s['grade'] != 'unmeasured']
        self.assertGreaterEqual(len(graded), 2)
        for s in graded:
            self.assertLess(s['shift_px'], 0.5, s)
        for s in report['overhead']:
            self.assertGreater(s['tiles'], 10, s)
            self.assertEqual(s['grade'], 'pass', s)
        # Reported for every view, and never graded.
        self.assertEqual(len(report['circular']), len(self.names))
        self.assertTrue(all('grade' not in s for s in report['circular']))

    def test_qa_sees_a_misregistered_view(self):
        # Move one view's camera 0.3 units sideways: about 8 px at its
        # standoff. Every pair it is in must fail; every other pair must not.
        d = self.dir / 'qa_negative'
        d.mkdir()
        cals = [self.set_dir / 'views' / Path(n).stem /
                f'{Path(n).stem}_calibration.json' for n in self.names]
        moved = json.loads(cals[0].read_text())
        moved['extrinsics'][0]['value']['center'][0] += 0.3
        (d / 'moved.json').write_text(json.dumps(moved))
        run([binary('pgs-localize-joint'), 'qa',
             '--calibration', d / 'moved.json',
             *[a for c in cals[1:] for a in ('--calibration', c)],
             '--mesh', self.mesh, '--report', d / 'report.json',
             '--threads', 2])
        report = json.loads((d / 'report.json').read_text())
        self.assertEqual(report['worst'], 'fail')
        moved_name = self.names[0]
        for s in report['pairs']:
            if s['grade'] == 'unmeasured':
                continue
            involved = moved_name in (s['source'], s['target'])
            self.assertEqual(s['grade'], 'fail' if involved else 'pass', s)
        self.assertTrue(any(moved_name in (s['source'], s['target'])
                            and s['grade'] == 'fail' for s in report['pairs']))

    def test_field_of_a_correct_calibration_is_flat(self):
        # The image carries the true distortion; its emitted calibration must
        # undistort it onto the render to well under a pixel, with nothing
        # radial left over.
        stem = Path(self.names[0]).stem
        report = self.dir / 'field.json'
        run([sys.executable, '-m', 'pgs_recon.viewset.field',
             '--calibration',
             self.set_dir / 'views' / stem / f'{stem}_calibration.json',
             '--image', self.dir / self.names[0], '--mesh', self.mesh,
             '--report', report, '--output', self.dir / 'field.png',
             '--threads', 2, '--path', toolchain.effective_prefix()])
        field = json.loads(report.read_text())
        self.assertGreater(field['tiles'], 10)
        self.assertLess(field['shift_px']['median'], 0.5, field)
        self.assertLess(abs(field['model']['radial_corner_px']), 0.5, field)
        self.assertTrue((self.dir / 'field.png').is_file())


@requires_scene
class TestPipelineVirtualOverhead(_AdjustFixture):
    """``pgs-localize-set`` with no registered overhead and no mask file: the
    overhead is rendered from the reference mesh, the mask from the views'
    vignette -- and every view textures one mesh, through that mask."""

    POSES = TestAdjust.POSES

    @classmethod
    def setUpClass(cls):
        try:
            import configargparse  # noqa: F401
        except ImportError:
            raise unittest.SkipTest('needs configargparse')
        super().setUpClass()
        d = cls.dir
        images = d / 'handheld'
        images.mkdir()
        for name in cls.names:
            shutil.copy(d / name, images / name)
        # What a copy to a non-Apple volume leaves beside each image.
        (images / f'._{cls.names[0]}').write_bytes(b'\0' * 4096)
        recon = d / 'recon'
        recon.mkdir()
        (recon / 'pgs-recon.json').write_text('{"stages": {}, "commands": {}}')
        cls.set_dir = d / 'set'
        argv = [sys.executable, '-m', 'pgs_recon.viewset.cli',
                '--recon-dir', recon, '--images', images,
                '--output', cls.set_dir, '--mesh', cls.mesh,
                '--ir-reference-mesh', cls.mesh, '--virtual-overhead',
                '--vignette-mask', '--camera', cls.start_cam,
                '--combined-texture', '--threads', 2,
                '--path', toolchain.effective_prefix()]
        cls.first = run(argv)
        cls.second = run(argv)
        cls.meta = json.loads((cls.set_dir / 'pgs-localize-set.json')
                              .read_text())

    def test_every_view_is_localized_through_the_render(self):
        self.assertEqual(self.meta['strategy']['prior'], 'virtual-overhead')
        self.assertEqual(sorted(self.meta['views']),
                         sorted(Path(n).stem for n in self.names))
        for stem, record in self.meta['views'].items():
            self.assertEqual(record['status'], 'done', stem)
        reference = self.set_dir / 'reference'
        for name in ('virtual_overhead_calibration.json',
                     'virtual_overhead.png', 'virtual_overhead_position.npy',
                     'vignette_mask.png'):
            self.assertTrue((reference / name).is_file(), name)
        self.assertFalse((reference / 'overhead_position.npy').exists())

    def test_the_shared_k_is_recovered(self):
        report = json.loads((self.set_dir / 'joint' / 'report.json')
                            .read_text())
        self.assertEqual(report['intrinsic_emitted'], 'adjusted')
        k = report['intrinsic']['adjusted']
        self.assertAlmostEqual(k['f'] / self.TRUE_K['f'], 1.0, delta=0.005)

    def test_qa_grades_only_the_pairs(self):
        report = json.loads((self.set_dir / 'qa' / 'report.json').read_text())
        self.assertEqual(report['overhead'], [])
        self.assertEqual(report['worst'], 'pass')
        self.assertTrue(any(s['grade'] == 'pass' for s in report['pairs']))

    def test_every_view_textures_one_mesh(self):
        self.assertEqual(self.meta['combined']['status'], 'done')
        obj = self.set_dir / 'combined' / 'combined.obj'
        text = obj.read_text()
        self.assertIn('vt ', text)
        self.assertEqual(text.count('\nv '),
                         self.mesh.read_text().count('\nv '))
        # The mask reached TextureMesh, undistorted, beside each image.
        undistorted = self.set_dir / 'combined' / 'undistorted'
        for name in self.names:
            self.assertTrue(
                (undistorted / f'{Path(name).stem}.mask.png').is_file(), name)
        commands = ' '.join(self.meta['commands'].values())
        self.assertIn('--ignore-mask-label 0', commands)

    def test_the_combined_texture_is_the_views(self):
        # Rendered back from a view's own calibration, the combined mesh is
        # that view's image up to one uniform shift: the views agree, so there
        # are no seams. The shift itself is not asserted. The renderer casts
        # each pixel's ray through ``u + 0.5`` while OpenMVS writes texels at
        # integer centers, so an OpenMVS texture renders back offset by up to
        # half a pixel however right it is.
        stem = Path(self.names[1]).stem
        render = self.dir / 'combined_render.png'
        run([binary('pgs-localize-joint'), 'position-map', '--calibration',
             self.set_dir / 'views' / stem / f'{stem}_calibration.json',
             '--mesh', self.set_dir / 'combined' / 'combined.obj',
             '--output', self.dir / 'combined_render.npy',
             '--output-image', render, '--threads', 2])
        from pgs_recon.viewset.field import measure, undistort
        query = undistort(
            self.set_dir / 'views' / stem / f'{stem}_calibration.json',
            self.dir / self.names[1])
        field = measure(query, cv2.imread(str(render), cv2.IMREAD_GRAYSCALE))
        self.assertGreater(field['tiles'], 10)
        self.assertLess(field['residual_px']['median'], 0.25, field)
        self.assertLess(abs(field['model']['radial_corner_px']), 0.5, field)
        self.assertLess(max(abs(t) for t in field['model']['translation_px']),
                        1.0, field)

    def test_a_second_run_rerenders_nothing(self):
        log = self.second.stdout + self.second.stderr
        self.assertIn('Virtual overhead exists, reusing', log)
        self.assertIn('Vignette mask exists, reusing', log)
        self.assertIn('Combined texture: current, skipping', log)
        for name in self.names:
            self.assertIn(f'{Path(name).stem}: current, skipping', log)


@requires_scene
class TestSceneConventions(unittest.TestCase):
    """The fixture's renderer and projection are each other's inverse,
    distortion included."""

    def test_projection_inverts_the_render_rays(self):
        view = scene.View(R=scene.rot_x(9) @ scene.DOWN,
                          C=np.array([2.0, 1.0, 60.0]), f=1600.0, cx=403.0,
                          cy=297.0, width=800, height=600,
                          k=(-0.05, 0.01, 0.0))
        pts = scene.plane_points(view)
        rows, cols = np.mgrid[0:600:37, 0:800:41]
        X = pts[rows.ravel(), cols.ravel()]
        uv = scene.project(view, X)
        centers = np.stack([cols.ravel() + 0.5, rows.ravel() + 0.5], 1)
        self.assertLess(np.abs(uv - centers).max(), 1e-6)


if __name__ == '__main__':
    unittest.main()
