"""The MiniGrid benchmark suites (`experiments/common/pairs.py`) and how
`experiments/minigrid_success_rate.py` matches runs to them.

A suite is only worth anything if every pair in it is a task the run's env can
actually pose: a lava pair whose lava sits on the spawn makes the env raise, one
whose goal is walled off by lava cannot be solved, and a goal image rendered
without the episode's lava is a z from a grid the episode does not have. None of
those fail loudly on their own, which is what these cover.
"""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import her_dream.goals as goals
from experiments.common import (
    LAVA_SEED,
    MIN_PLAN_LEN,
    PAIRS_SEED,
    agent_pose,
    bfs_plan,
    encode_goal_image,
    generate_lava_pairs,
    generate_pairs,
    make_suite,
    pinned_layout_cfg,
    unwrap_env,
)
from experiments.common.obs import onehot_action
from experiments.minigrid_success_rate import layout_mismatch, run_layout, suite_for
from her_dream.envs import make_env

SIZE = 10
N_LAVA = 3


def env_cfg(task="lava-grid_", **overrides):
    """A buildable env config, like a run's saved `config.env`."""
    raw = dict(
        task=task,
        env_size=SIZE,
        agent_start_pos_x=1,
        agent_start_pos_y=1,
        agent_start_dir=0,
        goal_pos_x=None,
        goal_pos_y=None,
        n_lava=N_LAVA,
        lava_pos=None,
        action_repeat=1,
        time_limit=200,
        render_mode="rgb_array",
        mission_text=False,
        agent_start_random=False,
        stochastic_classes=4,
        stochastic_rows=2,
        goal_type="full",
        **overrides,
    )
    return OmegaConf.create(goals.with_default_descriptors(raw))


@pytest.fixture(scope="module")
def lava_pairs():
    return generate_lava_pairs(SIZE, N_LAVA, n=200)


class TestLavaSuite:
    def test_deterministic(self, lava_pairs):
        assert generate_lava_pairs(SIZE, N_LAVA, n=200) == lava_pairs

    def test_same_tasks_as_random_goal(self, lava_pairs):
        """Pair i is random_goal's pair i plus lava: only the lava may differ, so the
        two suites' numbers compare pair for pair."""
        plain = generate_pairs(SIZE, n=200)
        task = ("index", "spawn", "goal", "square", "on_square", "block")
        for lava_pair, plain_pair in zip(lava_pairs, plain, strict=True):
            assert {k: lava_pair[k] for k in task} == {k: plain_pair[k] for k in task}

    def test_lava_only_lengthens_the_route(self, lava_pairs):
        plain = generate_pairs(SIZE, n=200)
        assert all(lv["plan_len"] >= p["plan_len"] for lv, p in zip(lava_pairs, plain, strict=True))

    def test_hopeless_lava_count_fails_loudly(self):
        """A count that seals every goal in raises instead of looping forever."""
        with pytest.raises(ValueError, match="no lava layout"):
            generate_lava_pairs(SIZE, (SIZE - 2) ** 2 - 3, n=1, max_draws=5)

    def test_every_pair_carries_its_lava(self, lava_pairs):
        for pair in lava_pairs:
            cells = [tuple(c) for c in pair["lava"]]
            assert len(cells) == N_LAVA
            assert len(set(cells)) == N_LAVA

    def test_lava_avoids_spawn_square_and_goal(self, lava_pairs):
        """The env raises on lava under the spawn or the square; a goal on lava is a death state."""
        for pair in lava_pairs:
            cells = {tuple(c) for c in pair["lava"]}
            assert tuple(pair["spawn"][0]) not in cells
            assert tuple(pair["square"]) not in cells
            assert tuple(pair["goal"][0]) not in cells

    def test_plan_len_is_measured_around_the_lava(self, lava_pairs):
        for pair in lava_pairs:
            plan = bfs_plan(SIZE, pair["spawn"][0], pair["spawn"][1], pair["goal"][0], None, lava=pair["lava"])
            assert plan is not None
            assert len(plan) == pair["plan_len"] >= MIN_PLAN_LEN

    def test_lava_actually_varies_between_pairs(self, lava_pairs):
        """Training resamples the lava every episode, so the suite must not pin one layout."""
        layouts = {tuple(sorted(map(tuple, p["lava"]))) for p in lava_pairs}
        assert len(layouts) > len(lava_pairs) // 2

    def test_make_suite_records_the_lava_count(self):
        pairs, meta = make_suite("lava_grid", SIZE, n_lava=N_LAVA, n=10)
        assert len(pairs) == 10
        assert meta["name"] == "lava_grid"
        assert meta["n_lava"] == N_LAVA
        assert meta["seed"] == PAIRS_SEED  # the tasks are random_goal's
        assert meta["lava_seed"] == LAVA_SEED

    def test_make_suite_needs_the_lava_count(self):
        with pytest.raises(ValueError, match="lava count"):
            make_suite("lava_grid", SIZE, n=10)

    def test_lava_free_suites_carry_no_lava_key(self):
        """Their records (and so every JSON already written against them) are unchanged."""
        pairs, meta = make_suite("random_goal", SIZE, n=20)
        assert all("lava" not in p for p in pairs)
        assert "n_lava" not in meta


class TestLavaPairsInTheRealEnv:
    """The suite and the env have to agree on the layout, pair by pair."""

    @pytest.mark.parametrize("index", range(0, 200, 25))
    def test_oracle_plan_arrives_alive(self, lava_pairs, index):
        """Pinning the pair builds the env without a collision error, places the lava
        where the pair says, and the full-pose BFS plan reaches the goal without dying."""
        pair = lava_pairs[index]
        (spawn_pos, spawn_dir), (goal_pos, goal_dir) = pair["spawn"], pair["goal"]
        cfg = pinned_layout_cfg(
            env_cfg(),
            goal_pos=pair["square"],
            agent_start_pos=spawn_pos,
            agent_start_dir=spawn_dir,
            lava_pos=pair["lava"],
        )
        env = make_env(cfg, 0)
        env.reset()
        assert sorted(map(tuple, env.get_wrapper_attr("lava_positions"))) == sorted(map(tuple, pair["lava"]))

        plan = bfs_plan(SIZE, spawn_pos, spawn_dir, goal_pos, goal_dir, lava=pair["lava"])
        n_actions = env.action_space.shape[0]
        for action in plan:
            _, _, done, _ = env.step(onehot_action(action, n_actions))
            assert not done
        assert agent_pose(unwrap_env(env)) == (tuple(goal_pos), goal_dir)


class _EchoAgent:
    """Stands in for the agent: returns the batch it was asked to encode."""

    device = "cpu"

    def encode_observation(self, batch):
        return batch


class TestGoalImageCarriesTheLava:
    def test_goal_image_is_rendered_on_the_pinned_lava(self):
        """On a freshly built env the lava is not placed until the first reset; the
        goal image must still depict it, not a lava-free grid."""
        lava = [(3, 3), (4, 5), (6, 2)]
        cfg = pinned_layout_cfg(env_cfg(), goal_pos=(8, 8), agent_start_pos=(1, 1), agent_start_dir=0, lava_pos=lava)
        target = ((5, 5), 1)

        lava_free = make_env(cfg, 0).get_wrapper_attr("goal_observation")(agent_pos=target[0], agent_dir=target[1])

        env = make_env(cfg, 0)
        encoded = encode_goal_image(_EchoAgent(), env, *target)
        expected = env.get_wrapper_attr("goal_observation")(agent_pos=target[0], agent_dir=target[1])

        assert torch.equal(encoded["image"][0], torch.as_tensor(expected["image"]))
        assert not np.array_equal(expected["image"], lava_free["image"])


class TestRunMatching:
    @pytest.mark.parametrize(
        "task,suite",
        [("lava-grid_", "lava_grid"), ("random-goal_", "random_goal"), ("fixed-goal_", "fixed_goal")],
    )
    def test_suite_for(self, task, suite):
        assert suite_for(env_cfg(task=task)) == suite

    def test_lava_run_matches_its_suite(self):
        _, suite = make_suite("lava_grid", SIZE, n_lava=N_LAVA, n=5)
        assert layout_mismatch(run_layout(env_cfg()), suite) is None

    def test_lava_run_on_a_lava_free_suite_is_refused(self):
        _, suite = make_suite("random_goal", SIZE, n=5)
        assert "lava run" in layout_mismatch(run_layout(env_cfg()), suite)

    def test_lava_free_run_on_the_lava_suite_is_refused(self):
        _, suite = make_suite("lava_grid", SIZE, n_lava=N_LAVA, n=5)
        assert "lava-free run" in layout_mismatch(run_layout(env_cfg(task="random-goal_")), suite)

    def test_different_lava_count_is_refused(self):
        _, suite = make_suite("lava_grid", SIZE, n_lava=N_LAVA + 1, n=5)
        assert "n_lava" in layout_mismatch(run_layout(env_cfg()), suite)
