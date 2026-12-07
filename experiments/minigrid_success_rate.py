"""How often does a trained agent actually reach the state its goal-z stands for?

Every verdict so far is either a z-space score or a 50-episode spot check whose
layout is resampled on every invocation, so two checkpoints are never asked the
same questions and a rerun does not reproduce its own number. This script fixes
the questions: a frozen suite of 1000 `(initial_state, goal_state)` pairs
(`experiments/common/pairs.py`), identical across executions and across models,
turning "success rate" into one comparable number per checkpoint.

This is the benchmark for the MiniGrid-style rooms (goal-grid and lava); an env
whose success is not "stand at this pose" (Crafter) needs a script of its own.

A pair is a ground-truth navigation task on the room: spawn pose in, target pose
out. There is one suite per env (`--suite`, auto-detected from the run's task),
because each env poses a different question:

  * `random_goal` — the tasks are **sampled**: random spawn pose, and a goal cell
    drawn **independently of the green square**, so this measures
    goal-conditioning ("go to the state this z stands for") rather than the
    built-in reach-the-square task the env rewards. Every pair is at least 4
    actions from the spawn, so none is solvable by standing still.
  * `fixed_goal` — the layout never moves, so the tasks are **enumerated**: from
    the one spawn the agent trained at, every interior cell in every facing (the
    `sweep` block: 252 poses on a 10x10 room), giving a complete map of the
    goal-conditioning instead of a sample. The remaining 748 pairs are sampled
    spawn/goal poses — spawns the agent never trained from — and the two blocks
    are reported separately so in- and out-of-distribution do not pool.
  * `lava_grid` — the `random_goal` tasks, pair for pair, each with a pinned
    lava layout added (`env.n_lava` cells, avoiding the spawn, the square and the
    goal cell, with the goal reachable *around* the lava), so the two suites'
    numbers differ only by the lava. The run is driven on its own `LavaGrid` env,
    never on a lava-free stand-in. Since the episode can now end before
    the budget runs out, every drive has three outcomes: success, death (stepped
    into lava) and timeout. The death rate is reported next to the success rate.

The layout is dictated per pair via `pinned_layout_cfg` — the controllable FixedGoal
env honours both the spawn and the square, and a lava run keeps its own env with
the pair's lava pinned — and the goal z comes from
`encode_goal_image`: the env renders the target state (green square at the pair's
position, agent at the target cell) and the frozen WM encodes it. Because we
render it, the state behind the goal z is known, so "did it arrive?" is a
ground-truth question.

Three measurements per pair:

  1. POLICY — the trained actor conditioned on the goal z. Success = the agent
     matches the full target pose (cell + facing); reaching the cell with the
     wrong facing is recorded separately. The rollout stops at the first pose
     match — that is the success event, nothing after it counts.
  2. RANDOM — the same driver on uniform-random actions: the floor a policy must
     beat to have learned anything.
  3. ORACLE — a BFS shortest path to the target pose (around any lava), then
     the posterior z at arrival vs the goal z, against the sampling floor (a
     second draw from the same logits). If the oracle cannot reproduce the goal z, no policy can, and
     the policy number for that run says nothing about the policy.

Usage — the trained checkpoints, on the GPU box:

    uv run python3 experiments/minigrid_success_rate.py --logdir logdir/full_train/fixed_goal/* --device cuda

    uv run python3 experiments/minigrid_success_rate.py \
        --logdir logdir/random_goal/posttrain_frozenwm_herbuf_goalbuf/01 \
                 logdir/random_goal/posttrain_frozenwm_normalbuf_goalbuf/01 \
        --device cuda

LEXA runs (`lexa=True`) load like any other: the policy scored is the goal
*achiever* (`agent.ac`), never the goal-agnostic explorer. Their reported
`mean_reward` is still the run's analytic goal reward — a diagnostic there, not
the learned temporal distance the achiever was actually trained on.

    uv run python3 experiments/minigrid_success_rate.py --logdir logdir/full_train/random_goal/lexa/* --device cuda

PEG runs (`env.goal_sample=peg`, on top of LEXA) are scored the same way — the
achiever on the benchmark's goal z, with PEG's goal selection and the Go-Explore
hand-off playing no part. Their search variant is recorded as `peg_search`. They
were trained with `env.time_limit=100`, so their default budget is 100 steps, not
1000; pass `--max-steps` explicitly when comparing them against other runs.

    uv run python3 experiments/minigrid_success_rate.py --logdir logdir/full_train/random_goal/peg/* --device cuda

Results are printed, nothing is written to disk: one line per checkpoint as it
finishes (success, death on lava, the random floor, the oracle, success by
distance), then a table comparing every checkpoint.

Runs whose room layout differs from the suite's are skipped rather than silently
mixed in: a different room size, a different fixed layout, a lava run on a
lava-free suite (or the reverse), or a lava run with a different `env.n_lava`.

    uv run python3 experiments/minigrid_success_rate.py --logdir logdir/lava/posttrain/* --device cuda

Cost: a failed pair burns the whole step budget (default: the run's
`env.time_limit`, 1000), so the worst case is ~1M WM steps per policy per model,
doubled by the random baseline. Successes stop early, and `--max-steps` shortens
the budget. Each checkpoint's line is printed as soon as it finishes, so a long
multi-model run interrupted midway still leaves the finished ones in its log.

Local smoke test (CPU, ~1 min):

    uv run python3 experiments/minigrid_success_rate.py \
        --logdir logdir/full_train/fixed_goal/max_cosine_normal \
        --pairs 20 --max-steps 100 --device cpu
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from experiments.common import (  # noqa: E402
    actor_policy,
    add_common_args,
    agent_pose,
    bfs_plan,
    encode_goal_image,
    groups_matched,
    has_lava,
    lava_pos,
    load_agent,
    make_suite,
    oracle_z_check,
    pinned_layout_cfg,
    posterior_rollout,
    random_policy,
    reward_of,
    suite_of,
    unwrap_env,
)
from her_dream import goals  # noqa: E402
from her_dream.envs import make_env  # noqa: E402

# Success rate is reported per distance band as well as overall: the interesting
# failure signature is whether it decays with how far the goal is. The 1-3 band
# only fills for the fixed_goal sweep, which enumerates the near-spawn poses the
# sampled suite filters out.
BUCKETS = [(1, 3), (4, 8), (9, 14), (15, 10**6)]

# The blocks a suite can be made of (see experiments/common/pairs.py).
BLOCKS = ["sweep", "random"]

# The env suite half of `env.task` -> the benchmark suite that scores it. A new
# MiniGrid room env joins the benchmark by getting an entry here and a generator
# in `experiments/common/pairs.make_suite`.
SUITE_OF_TASK = {"random-goal": "random_goal", "fixed-goal": "fixed_goal", "lava-grid": "lava_grid"}


def bucket_label(plan_len: int) -> str:
    """The distance band a pair belongs to, e.g. '4-8' or '15+'."""
    for lo, hi in BUCKETS:
        if lo <= plan_len <= hi:
            return f"{lo}-{hi}" if hi < 10**6 else f"{lo}+"
    raise ValueError(f"plan_len {plan_len} outside the buckets")


# ------------------------------------------------------------------ the drive


def drive(agent, spec, env, policy, goal, target_pos, target_dir, device, max_steps, seed):
    """Run `policy` on the goal z until the target pose is reached or the budget runs out.

    Records the ground truth (did it arrive, when, how close did it get) next to
    the z-space view (how many groups matched, what reward the run's own goal_type
    would have paid) and the per-step confusion between the two: false positives
    (reward fires at the wrong pose) say the z does not identify the state; false
    negatives (at the pose, no reward) say there was no signal to learn from.

    On a lava env the rollout can also end early by death: the step that walks
    into lava returns `done` with the agent standing on a lava cell. That is told
    apart from the time limit (also `done`) by where the agent stands, read off
    the live env, so a drive ends in exactly one of success, death or timeout.
    """
    base = unwrap_env(env)
    S = goal.shape[1]
    steps_to_cell, steps_to_pose, steps_to_death = None, None, None
    min_dist, groups_seen, rewards = None, [], []
    conf = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    for step in posterior_rollout(agent, env, policy, device, max_steps=max_steps, seed=seed):
        pos, direction = agent_pose(base)
        if step.done and pos in set(lava_pos(base)):
            # The death state is not scored: nothing after the episode's end
            # counts, and the posterior here is of a state no goal points at.
            steps_to_death = step.t
            break
        dist = abs(pos[0] - target_pos[0]) + abs(pos[1] - target_pos[1])
        min_dist = dist if min_dist is None else min(min_dist, dist)
        if pos == target_pos and steps_to_cell is None:
            steps_to_cell = step.t
        pose_match = (pos, direction) == (target_pos, target_dir)
        if pose_match and steps_to_pose is None:
            steps_to_pose = step.t

        matched = groups_matched(step.stoch, goal)
        groups_seen.append(matched)
        rewards.append(reward_of(agent, spec, step.stoch, step.logit, goal))
        z_match = matched == S
        conf["tp" if (z_match and pose_match) else "fp" if z_match else "fn" if pose_match else "tn"] += 1

        if pose_match:
            break  # the success event: nothing after it counts

    return {
        "success": steps_to_pose is not None,
        "reached_cell": steps_to_cell is not None,
        "died": steps_to_death is not None,
        "steps_to_pose": steps_to_pose,
        "steps_to_cell": steps_to_cell,
        "steps_to_death": steps_to_death,
        "min_dist": min_dist,
        "best_groups": max(groups_seen),
        "mean_reward": float(np.mean(rewards)),
        "steps_run": len(groups_seen) - 1,
        "confusion": conf,
    }


def run_pair(agent, spec, env_cfg, pair, device, max_steps, rng, base_seed, skip_random, skip_oracle):
    """Evaluate one benchmark pair: build its layout and goal, then run the drives."""
    size = int(env_cfg.env_size)
    (spawn_pos, spawn_dir) = tuple(pair["spawn"][0]), pair["spawn"][1]
    (target_pos, target_dir) = tuple(pair["goal"][0]), pair["goal"][1]

    # Only the lava suite's pairs carry "lava"; for every other suite this is None,
    # which pinned_layout_cfg ignores on a lava-free run.
    lava = pair.get("lava")
    episode_cfg = pinned_layout_cfg(
        env_cfg, goal_pos=pair["square"], agent_start_pos=spawn_pos, agent_start_dir=spawn_dir, lava_pos=lava
    )
    env = make_env(episode_cfg, 0)
    # The green square (and the lava) sit at the pair's cells in BOTH the goal image
    # and the live episode, so the goal is consistent with the episode by
    # construction; only the target cell is independent of the square.
    goal = encode_goal_image(agent, env, target_pos, target_dir)
    # Reproducible resets; the layout itself is dictated by episode_cfg.
    seed = base_seed + pair["index"]

    record = {
        "index": pair["index"],
        "spawn": pair["spawn"],
        "goal": pair["goal"],
        "square": pair["square"],
        "plan_len": pair["plan_len"],
        "on_square": pair["on_square"],
        "block": pair["block"],
        **({"lava": lava} if lava is not None else {}),
        "policy": drive(
            agent, spec, env, actor_policy(agent, goal), goal, target_pos, target_dir, device, max_steps, seed
        ),
    }
    if not skip_random:
        record["random"] = drive(
            agent, spec, env, random_policy(rng), goal, target_pos, target_dir, device, max_steps, seed
        )
    if not skip_oracle:
        # The full-pose plan, unlike the cell-only distance the suite filters on;
        # routed around the lava, which would otherwise end the oracle's episode.
        plan = bfs_plan(size, spawn_pos, spawn_dir, target_pos, target_dir, lava=lava or ())
        record["oracle"] = oracle_z_check(agent, spec, env, goal, target_pos, target_dir, plan, device, seed=seed)
    return record


# ------------------------------------------------------------- aggregation


def _rates(records, key):
    """Headline numbers for one driver ('policy' or 'random') over the suite."""
    runs = [r[key] for r in records]
    steps = [r["steps_to_pose"] for r in runs if r["steps_to_pose"] is not None]
    deaths = [r["steps_to_death"] for r in runs if r["steps_to_death"] is not None]
    return {
        "success_rate": float(np.mean([r["success"] for r in runs])),
        # Success, death and timeout partition the drives; on a lava-free suite
        # nothing can die, so this is 0 there.
        "death_rate": float(np.mean([r["died"] for r in runs])),
        "mean_steps_to_death": float(np.mean(deaths)) if deaths else None,
        "reach_cell_rate": float(np.mean([r["reached_cell"] for r in runs])),
        "mean_steps_to_pose": float(np.mean(steps)) if steps else None,
        "median_steps_to_pose": float(np.median(steps)) if steps else None,
        "mean_min_dist": float(np.mean([r["min_dist"] for r in runs])),
        "mean_best_groups": float(np.mean([r["best_groups"] for r in runs])),
        "mean_reward": float(np.mean([r["mean_reward"] for r in runs])),
    }


def summarize(records, S, has_random, has_oracle):
    """Aggregate the per-pair records into the reported summary."""
    summary = {"pairs": len(records), "groups_total": S, "policy": _rates(records, "policy")}

    by_bucket = {}
    for label in [bucket_label(lo) for lo, _ in BUCKETS]:
        group = [r for r in records if bucket_label(r["plan_len"]) == label]
        by_bucket[label] = {
            "pairs": len(group),
            "success_rate": float(np.mean([r["policy"]["success"] for r in group])) if group else None,
            "death_rate": float(np.mean([r["policy"]["died"] for r in group])) if group else None,
            "reach_cell_rate": float(np.mean([r["policy"]["reached_cell"] for r in group])) if group else None,
        }
    summary["policy_by_distance"] = by_bucket

    # The blocks answer different questions — the fixed_goal sweep is the spawn
    # the agent trained from, the random block is one it never saw — so pooling
    # them would hide exactly the in- vs out-of-distribution gap.
    summary["policy_by_block"] = {
        block: {"pairs": len(group), **_rates(group, "policy")}
        for block in BLOCKS
        if (group := [r for r in records if r["block"] == block])
    }

    conf = {k: sum(r["policy"]["confusion"][k] for r in records) for k in ("tp", "fp", "fn", "tn")}
    z_fires = conf["tp"] + conf["fp"]
    at_target = conf["tp"] + conf["fn"]
    summary["confusion"] = {
        **conf,
        # Of the steps where the reward fired, how many were at the wrong pose?
        "false_positive_rate": float(conf["fp"] / z_fires) if z_fires else None,
        # Of the steps at the target pose, how many produced no reward?
        "false_negative_rate": float(conf["fn"] / at_target) if at_target else None,
    }

    if has_random:
        summary["random"] = _rates(records, "random")
    if has_oracle:
        oracles = [r["oracle"] for r in records]
        summary["oracle"] = {
            "arrived_rate": float(np.mean([o["arrived"] for o in oracles])),
            "mean_groups": float(np.mean([o["groups"] for o in oracles])),
            "full_match_rate": float(np.mean([o["full"] for o in oracles])),
            "mean_reward": float(np.mean([o["reward"] for o in oracles])),
            "floor_mean_groups": float(np.mean([o["floor_groups"] for o in oracles])),
            "floor_full_rate": float(np.mean([o["floor_full"] for o in oracles])),
            "mean_plan_len": float(np.mean([o["plan_len"] for o in oracles])),
        }
    return summary


# -------------------------------------------------------------- evaluation


def evaluate(agent, config, env_cfg, pairs, suite, device, max_steps, seed, skip_random, skip_oracle):
    """Run the whole suite against one already-loaded checkpoint, print it, return its summary."""
    if suite_of(env_cfg) not in SUITE_OF_TASK:
        print(f"  ! {env_cfg.task} is not a MiniGrid room task; the layout override will not apply")
    spec = goals.make_goal_spec(config.model)
    S = agent.rssm._stoch
    budget = int(env_cfg.time_limit) if max_steps is None else int(max_steps)
    rng = np.random.default_rng(seed)

    records = []
    # Per-pair progress with an ETA, because the runtime is wildly uneven: a solved
    # pair stops at the success step while a failed one burns the whole budget
    # (x2 for the random baseline), so elapsed time alone says nothing about how
    # far along the suite is. The postfix carries the running success rate and the
    # last pair's step count — the latter is why a pair was slow.
    progress = tqdm(pairs, desc="    pairs", unit="pair", dynamic_ncols=True, leave=False)
    for pair in progress:
        records.append(
            run_pair(agent, spec, env_cfg, pair, device, budget, rng, suite["seed"], skip_random, skip_oracle)
        )
        solved = sum(r["policy"]["success"] for r in records)
        progress.set_postfix(
            success=f"{100 * solved / len(records):.1f}%",
            steps=records[-1]["policy"]["steps_run"],
            refresh=False,
        )

    summary = summarize(records, S, not skip_random, not skip_oracle)
    line = (
        f"  success {100 * summary['policy']['success_rate']:.1f}% "
        f"(cell {100 * summary['policy']['reach_cell_rate']:.1f}%)"
    )
    blocks = summary["policy_by_block"]
    if len(blocks) > 1:
        line += " [" + ", ".join(f"{b} {100 * blocks[b]['success_rate']:.1f}%" for b in BLOCKS if b in blocks) + "]"
    lava_suite = "n_lava" in suite
    if lava_suite:
        line += f", died {100 * summary['policy']['death_rate']:.1f}%"
    if not skip_random:
        line += f" vs random {100 * summary['random']['success_rate']:.1f}%"
        if lava_suite:
            line += f" (died {100 * summary['random']['death_rate']:.1f}%)"
    if not skip_oracle:
        oracle = summary["oracle"]
        line += f" | oracle full {100 * oracle['full_match_rate']:.0f}% ({oracle['mean_groups']:.1f}/{S} groups)"
    print(line)
    # Whether success decays with distance is the interesting failure signature;
    # an empty band (the 1-3 one outside the fixed_goal sweep) prints as "-".
    bands = []
    for band, b in summary["policy_by_distance"].items():
        rate = "-" if b["success_rate"] is None else f"{100 * b['success_rate']:.1f}%"
        bands.append(f"{band} {rate} (n={b['pairs']})")
    print("  by distance: " + ", ".join(bands))
    return summary


# --------------------------------------------------------------- suite choice


def suite_for(env_cfg) -> str:
    """The suite a run's task calls for (`random_goal` for anything unrecognised)."""
    return SUITE_OF_TASK.get(suite_of(env_cfg), "random_goal")


def run_layout(env_cfg) -> dict:
    """The room a run was trained in: size, spawn pose, green square, lava count.

    `random_goal` configs carry no `goal_pos_*` — the square moves every episode —
    so `square` is None there, and only the enumerated suite (which needs a fixed
    one) ever reads it. `n_lava` is None on a lava-free run.
    """
    square = None
    if env_cfg.get("goal_pos_x") is not None:
        square = (int(env_cfg.goal_pos_x), int(env_cfg.goal_pos_y))
    return {
        "size": int(env_cfg.env_size),
        "spawn": ((int(env_cfg.agent_start_pos_x), int(env_cfg.agent_start_pos_y)), int(env_cfg.agent_start_dir)),
        "square": square,
        "n_lava": int(env_cfg.n_lava) if has_lava(env_cfg) else None,
    }


def layout_mismatch(layout, suite) -> str | None:
    """Why this run cannot be scored on `suite`, or None if it can.

    The room size always matters (the suite enumerates or samples cells in it).
    So does lava, both ways: a lava run's WM was trained on grids with lava, so a
    lava-free suite measures it off-distribution (and `pinned_layout_cfg` refuses
    a lava run without `lava_pos`), while a lava suite would hand a lava-free run
    hazards it never saw. Between lava runs the count must match too, since it is
    what the suite's layouts were drawn with. The spawn and square matter only for
    the enumerated suite, which was built against one specific layout and would
    otherwise be asking a different question of this run than of the first.
    """
    if layout["size"] != suite["size"]:
        return f"env_size={layout['size']} differs from the suite's {suite['size']}"
    suite_lava = suite.get("n_lava")
    if (layout["n_lava"] is None) != (suite_lava is None):
        if layout["n_lava"] is None:
            return f"a lava-free run cannot be scored on the {suite['name']} suite, whose pairs carry lava"
        return f"a lava run cannot be scored on the lava-free {suite['name']} suite (its WM was trained with lava)"
    if layout["n_lava"] != suite_lava:
        return f"n_lava={layout['n_lava']} differs from the suite's {suite_lava}"
    if "sweep" not in suite:
        return None
    if layout["square"] is None:
        return "no fixed green square (goal_pos_*), which the enumerated suite is built against"
    spawn = [list(layout["spawn"][0]), layout["spawn"][1]]
    if spawn != suite["spawn"]:
        return f"spawn {spawn} differs from the suite's {suite['spawn']}"
    if list(layout["square"]) != suite["square"]:
        return f"green square {list(layout['square'])} differs from the suite's {suite['square']}"
    return None


def main():
    # conflict_handler: this script takes several logdirs, overriding the single
    # --logdir that add_common_args defines (--device / --seed come from there).
    parser = add_common_args(argparse.ArgumentParser(description=__doc__, conflict_handler="resolve"))
    parser.add_argument("--logdir", required=True, nargs="+", help="One or more run dirs to evaluate")
    parser.add_argument(
        "--suite",
        choices=["auto", *SUITE_OF_TASK.values()],
        default="auto",
        help="Which benchmark suite to run (default: from the first run's task)",
    )
    parser.add_argument("--pairs", type=int, default=None, help="Evaluate only the first N pairs (smoke tests)")
    parser.add_argument("--max-steps", type=int, default=None, help="Step budget per pair (default: env.time_limit)")
    parser.add_argument("--skip-random", action="store_true", help="Skip the random-action baseline")
    parser.add_argument("--skip-oracle", action="store_true", help="Skip the BFS-oracle z-check")
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    summaries = {}
    pairs, suite = None, None
    for logdir in args.logdir:
        print(f"\n=== {logdir} ===")
        agent, config, env_cfg = load_agent(logdir, args.device)
        layout = run_layout(env_cfg)
        if pairs is None:
            # The suite is a pure function of the room (size, for fixed_goal the
            # spawn/square it enumerates against, for lava_grid the lava count):
            # build it once from the first run and reuse it for every checkpoint —
            # that shared identity is exactly what makes the numbers comparable.
            name = args.suite if args.suite != "auto" else suite_for(env_cfg)
            if name == "lava_grid" and layout["n_lava"] is None:
                # make_suite needs a lava count, which only a lava run has.
                parser.error(f"--suite lava_grid needs a lava-grid run first; {logdir} is {env_cfg.task}")
            pairs, suite = make_suite(
                name, layout["size"], spawn=layout["spawn"], square=layout["square"], n_lava=layout["n_lava"]
            )
            if (mismatch := layout_mismatch(layout, suite)) is not None:
                # Only reachable through an explicit --suite (e.g. a lava run forced
                # onto random_goal): auto always picks the run's own suite.
                parser.error(f"--suite {name} cannot score {logdir}: {mismatch}")
            if args.pairs:
                pairs = pairs[: args.pairs]
            print(
                f"  suite: {name}, {len(pairs)} pairs, {layout['size']}x{layout['size']} room, "
                f"seed {suite['seed']}, min plan {suite['min_plan_len']}"
                + (f", sweep {suite['sweep']} from {suite['spawn']}" if "sweep" in suite else "")
                + (f", {suite['n_lava']} lava per pair" if "n_lava" in suite else "")
            )
        elif (mismatch := layout_mismatch(layout, suite)) is not None:
            print(f"  ! skipped: {mismatch}")
            continue

        summaries[logdir] = evaluate(
            agent,
            config,
            env_cfg,
            pairs,
            suite,
            args.device,
            args.max_steps,
            args.seed,
            args.skip_random,
            args.skip_oracle,
        )

    if not summaries:
        print("\n  nothing evaluated")
        return
    print_table(summaries, lava="n_lava" in suite, skip_random=args.skip_random, skip_oracle=args.skip_oracle)


def print_table(summaries, lava, skip_random, skip_oracle):
    """One row per checkpoint, so a multi-run comparison reads at a glance."""
    columns = ["success", "cell"] + (["died"] if lava else [])
    if not skip_random:
        columns += ["random"] + (["rnd died"] if lava else [])
    if not skip_oracle:
        columns += ["oracle"]
    width = max(len(name) for name in summaries)
    print(f"\n  {'run':<{width}}  " + "  ".join(f"{c:>8}" for c in columns))
    for name, s in summaries.items():
        cells = [s["policy"]["success_rate"], s["policy"]["reach_cell_rate"]]
        cells += [s["policy"]["death_rate"]] if lava else []
        if not skip_random:
            cells += [s["random"]["success_rate"]] + ([s["random"]["death_rate"]] if lava else [])
        if not skip_oracle:
            cells += [s["oracle"]["full_match_rate"]]
        print(f"  {name:<{width}}  " + "  ".join(f"{100 * v:>7.1f}%" for v in cells))


if __name__ == "__main__":
    main()
