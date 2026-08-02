"""ViZDoom adapter: 3D pixel observations with privileged simulator state.

Laptop-testable, unlike `dmc_env.py`. vizdoom ships prebuilt wheels and needs no C
toolchain, so this module and its tests run without the cluster and without a GPU.
Only training needs the cluster.

**Observations are 64x64 RGB, kept as `uint8`.** The replay buffer for the pixel
arm holds ~800,000 frames; that is 9.8 GB as uint8 and 39 GB as float32, and the
second number does not fit a node. Normalisation happens once, inside the conv
encoder, after the transfer to device.

**The crop is a decision, not a default.** ViZDoom's smallest screen mode is
160x120 and it has no square modes, so 64x64 requires resampling. Resizing 4:3
straight to square compresses the horizontal axis by a third and distorts exactly
the geometry the model has to learn, so the frame is centre-cropped to 120x120
first.

**Privileged state is `(x, y, cos(angle), sin(angle), health)`** — the role
`qpos`/`qvel` play for MuJoCo. Divergence is measured on this, not on pixels, so
`state_distance` is reused unchanged and no perceptual metric is needed for the
label.

**The angle is encoded as a unit vector, not degrees.** ViZDoom reports heading in
[0, 360) and it wraps. Dimension-normalised L2 on the raw value calls 359 deg and
1 deg 358 apart when they are 2 apart, which would have inflated divergence
enormously on `defend_the_center` -- measured there, heading spans 358 deg while
position does not move at all, so the label would have been almost entirely this
artefact.
"""

import os
from typing import Any

import numpy as np

OBS_SIDE = 64
RAW_WIDTH = 160
RAW_HEIGHT = 120

#: (x, y, cos angle, sin angle, health)
PRIVILEGED_DIM = 5


def encode_privileged(x: float, y: float, angle_deg: float, health: float) -> np.ndarray:
    """Pack ViZDoom game variables into a distance-safe state vector.

    The heading becomes a unit vector so that no pair of nearby headings is ever
    far apart numerically. Everything downstream measures divergence with
    dimension-normalised L2, which has no notion of a periodic axis.
    """
    radians = np.deg2rad(float(angle_deg))
    return np.array(
        [float(x), float(y), np.cos(radians), np.sin(radians), float(health)], dtype=float
    )


class VizdoomEnvAdapter:
    """Deterministic ViZDoom environment exposing privileged state.

    Args:
        scenario: name of a built-in scenario, e.g. "basic", "my_way_home".
        n_substeps: control-repeat per `step`, mirroring the MuJoCo adapter.
    """

    #: Square centre-crop applied before resizing; see module docstring.
    crop_size = RAW_HEIGHT

    def __init__(self, scenario: str, n_substeps: int = 1) -> None:
        if n_substeps < 1:
            raise ValueError(f"n_substeps must be >= 1, got {n_substeps}")

        import vizdoom as vzd

        config = os.path.join(vzd.scenarios_path, f"{scenario}.cfg")
        if not os.path.isfile(config):
            raise ValueError(f"unknown vizdoom scenario {scenario!r}: no config at {config}")

        self.scenario = scenario
        self._config = config
        self._n_substeps = n_substeps
        self._vzd = vzd
        self._game: Any | None = None
        self._needs_reset = True

        self.state_dim = OBS_SIDE * OBS_SIDE * 3

        # Probe once so action_dim is known before the first reset, matching the
        # DMC adapter's contract.
        probe = self._build_game(seed=0)
        self.action_dim = len(probe.get_available_buttons())
        probe.close()

    # -- construction ----------------------------------------------------

    def _build_game(self, *, seed: int) -> Any:
        vzd = self._vzd
        game = vzd.DoomGame()
        game.load_config(self._config)
        game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        game.set_screen_format(vzd.ScreenFormat.RGB24)
        game.set_window_visible(False)  # headless: no X display, no EGL needed
        game.set_available_game_variables(
            [
                vzd.GameVariable.POSITION_X,
                vzd.GameVariable.POSITION_Y,
                vzd.GameVariable.ANGLE,
                vzd.GameVariable.HEALTH,
            ]
        )
        # Must precede init(); setting it afterwards does not reseed the episode.
        game.set_seed(int(seed))
        game.init()
        return game

    def _require_game(self) -> Any:
        if self._game is None or self._needs_reset:
            raise RuntimeError("environment must be reset before use")
        return self._game

    # -- observation pipeline --------------------------------------------

    def raw_frame(self) -> np.ndarray:
        """The unprocessed `(120, 160, 3)` screen buffer."""
        state = self._require_game().get_state()
        return np.asarray(state.screen_buffer, dtype=np.uint8)

    def to_observation(self, frame: np.ndarray) -> np.ndarray:
        """Centre-crop to square, resize to 64x64, flatten. Stays `uint8`."""
        from PIL import Image

        if frame.shape != (RAW_HEIGHT, RAW_WIDTH, 3):
            raise ValueError(
                f"expected frame shape {(RAW_HEIGHT, RAW_WIDTH, 3)}, got {frame.shape}"
            )

        left = (RAW_WIDTH - self.crop_size) // 2
        square = frame[:, left : left + self.crop_size, :]
        # Pillow 10 moved the filters onto Image.Resampling; Image.BILINEAR is a
        # deprecated alias that mypy no longer sees.
        resized = Image.fromarray(square).resize((OBS_SIDE, OBS_SIDE), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8).ravel()

    def _observe(self) -> np.ndarray:
        return self.to_observation(self.raw_frame())

    # -- protocol --------------------------------------------------------

    def reset(self, seed: int) -> np.ndarray:
        # Rebuilt rather than restarted: set_seed only takes effect at init(), so
        # reusing a game silently ignores the new seed and every "reproducible"
        # rollout would share one stream.
        if self._game is not None:
            self._game.close()
        self._game = self._build_game(seed=seed)
        self._needs_reset = False
        return self._observe()

    def step(self, action: np.ndarray) -> np.ndarray:
        game = self._require_game()
        action = np.asarray(action, dtype=float)
        if action.shape != (self.action_dim,):
            raise ValueError(f"expected action shape {(self.action_dim,)}, got {action.shape}")

        buttons = [int(round(float(v))) for v in action]
        for _ in range(self._n_substeps):
            game.make_action(buttons)
            # `basic` ends in a few dozen steps but rollouts are fixed-horizon. A
            # finished episode yields no state, which would surface as a black
            # frame and read as divergence rather than as an episode boundary.
            if game.is_episode_finished():
                game.new_episode()
        return self._observe()

    def privileged_state(self) -> np.ndarray:
        state = self._require_game().get_state()
        x, y, angle, health = (float(v) for v in state.game_variables)
        return encode_privileged(x, y, angle, health)

    def sample_action(self, rng: np.random.Generator) -> np.ndarray:
        """One-hot over the scenario's buttons, drawn from `rng` alone.

        Discrete, unlike the continuous MuJoCo/DMC actions, but the protocol only
        requires an array. Using the passed generator and nothing else is what
        keeps rollouts reproducible.
        """
        action = np.zeros(self.action_dim, dtype=float)
        action[int(rng.integers(self.action_dim))] = 1.0
        return action

    def close(self) -> None:
        if self._game is not None:
            self._game.close()
            self._game = None
        self._needs_reset = True
