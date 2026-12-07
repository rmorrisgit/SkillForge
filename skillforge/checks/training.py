"""Training checks (tiny configs in a temp dir): PPO training is reproducible for a fixed seed and unaffected by
evaluation during training; model + VecNormalize save, reload and evaluate identically on every evaluation suite;
the same for features_v1, features_v2 and the life penalty."""
import glob, json, os, shutil, tempfile

from skillforge.checks import CONFIG, check


def run(ctx):
    from stable_baselines3 import PPO
    from skillforge import evaluate, train
    tmp = tempfile.mkdtemp(prefix="skillforge_check_")
    try:
        text = open(CONFIG, encoding="utf-8").read()
        for old, new, n in [("max_episode_steps = 10000", "max_episode_steps = 500", 1), ("n_envs = 8", "n_envs = 2", 1),
                            ("n_steps = 256", "n_steps = 64", 1), ("batch_size = 512", "batch_size = 64", 1),
                            ("checkpoint_freq = 100_000", "checkpoint_freq = 128", 1), ("freq = 100_000", "freq = 128", 1),
                            ("episodes = 30", "episodes = 3", 2)]:
            assert text.count(old) == n, f"check config edit failed: {old}"
            text = text.replace(old, new)
        tiny, tiny_noeval = os.path.join(tmp, "tiny.toml"), os.path.join(tmp, "tiny_noeval.toml")
        open(tiny, "w", encoding="utf-8").write(text)
        open(tiny_noeval, "w", encoding="utf-8").write(text.replace("freq = 128", "freq = 1_000_000"))
        d1, d2, d3 = (os.path.join(tmp, x) for x in "abc")
        for d, c in ((d1, tiny), (d2, tiny), (d3, tiny_noeval)):
            train.main(["--config", c, "--seed", "1", "--timesteps", "256", "--run-dir", d])
        p1, p2, p3 = (PPO.load(os.path.join(d, "model.zip"), device="cpu").policy.state_dict() for d in (d1, d2, d3))
        check("same seed -> identical trained parameters", all((p1[k] == p2[k]).all() for k in p1))
        check("evaluating during training (incl. sampled actions) does not change training", all((p1[k] == p3[k]).all() for k in p1))
        files = ["config.json", "meta.json", "model.zip", "vecnormalize.pkl", "progress.csv", "eval_history.csv",
                 "train_summary.json", "evals/128.json", "evals/256.json", "evals/final.json"]
        missing = [f for f in files if not os.path.exists(os.path.join(d1, f))]
        ckpts = sorted(os.path.basename(f) for f in glob.glob(os.path.join(d1, "checkpoints", "*")))
        check("run directory complete, checkpoints saved with VecNormalize stats", not missing and
              ckpts == ["model_128_steps.zip", "model_256_steps.zip", "model_vecnormalize_128_steps.pkl", "model_vecnormalize_256_steps.pkl"],
              f"missing={missing} checkpoints={ckpts}")
        cfg1 = evaluate.run_config(d1)
        envs = evaluate.make_eval_envs(cfg1, os.path.join(d1, "vecnormalize.pkl"))
        check("reloaded VecNormalize has trained statistics, frozen, unnormalized reward",
              all(not vn.training and not vn.norm_reward and all(vn.obs_rms[k].count > 100 for k in cfg1["normalize"]["obs_keys"])
                  for vn in envs.values()))
        for vn in envs.values():
            vn.close()
        summaries = lambda rec: {k: v["summary"] for k, v in rec["suites"].items()}
        final = json.load(open(os.path.join(d1, "train_summary.json")))["final_eval"]
        r = evaluate.main(["--run", d1, "--out-dir", os.path.join(tmp, "post")])
        check("reloaded model + VecNormalize evaluate exactly as at the end of training (every suite)",
              summaries(r) == final and set(final) == {"det_fixed", "sto_fixed", "det_noop30"})
        r2 = evaluate.main(["--run", d1, "--checkpoint", "128", "--out-dir", os.path.join(tmp, "post")])
        during = json.load(open(os.path.join(d1, "evals", "128.json")))
        check("checkpoint evaluated later == evaluation during training at that step", summaries(r2) == summaries(during))
        noop = [e["noop_start"] for e in r2["suites"]["det_noop30"]["episodes"]]
        check("no-op suite uses varied seeded starts; fixed suites start at 0", len(set(noop)) > 1 and
              all(e["noop_start"] == 0 for e in r2["suites"]["sto_fixed"]["episodes"]), str(noop))
        try:
            evaluate.main(["--run", d1, "--out-dir", os.path.join(tmp, "post")])
            check("existing evaluation results are never overwritten", False)
        except FileExistsError:
            check("existing evaluation results are never overwritten", True)

        ftext = text.replace("[env]\n", '[env]\npolicy_obs = "features_v1"\n', 1).replace(
            'obs_keys = ["pacman", "ghosts", "stats"]', "obs_keys = []", 1)
        assert 'policy_obs = "features_v1"' in ftext and "obs_keys = []" in ftext, "features check config edit failed"
        ftiny = os.path.join(tmp, "tiny_features.toml")
        open(ftiny, "w", encoding="utf-8").write(ftext)
        f1, f2 = os.path.join(tmp, "f1"), os.path.join(tmp, "f2")
        for d in (f1, f2):
            train.main(["--config", ftiny, "--seed", "1", "--timesteps", "256", "--run-dir", d])
        m1 = PPO.load(os.path.join(f1, "model.zip"), device="cpu")
        q1, q2 = m1.policy.state_dict(), PPO.load(os.path.join(f2, "model.zip"), device="cpu").policy.state_dict()
        check("features_v1: same seed -> identical trained parameters; policy input is the features space",
              all((q1[k] == q2[k]).all() for k in q1) and set(m1.observation_space.spaces) == {"pellets", "power_pills", "pacman", "ghosts", "stats"})
        fenvs = evaluate.make_eval_envs(evaluate.run_config(f1), os.path.join(f1, "vecnormalize.pkl"))
        check("features_v1: observations are not running-normalized (fixed scale), rewards unnormalized in evaluation",
              all(not vn.norm_obs and not vn.norm_reward for vn in fenvs.values()))
        for vn in fenvs.values():
            vn.close()
        ffinal = json.load(open(os.path.join(f1, "train_summary.json")))["final_eval"]
        fr = evaluate.main(["--run", f1, "--out-dir", os.path.join(tmp, "fpost")])
        fr2 = evaluate.main(["--run", f1, "--checkpoint", "128", "--out-dir", os.path.join(tmp, "fpost")])
        fduring = json.load(open(os.path.join(f1, "evals", "128.json")))
        check("features_v1: reloaded final model and checkpoint evaluate exactly as during training",
              summaries(fr) == ffinal and summaries(fr2) == summaries(fduring))
        check("features_v1 run is distinguished by training_hash; eval protocol identical",
              fr["training_hash"] != r["training_hash"] and fr["eval_hash"] == r["eval_hash"])

        v2text = ftext.replace('policy_obs = "features_v1"', 'policy_obs = "features_v2"', 1)
        v2tiny = os.path.join(tmp, "tiny_features_v2.toml")
        open(v2tiny, "w", encoding="utf-8").write(v2text)
        g1, g2 = os.path.join(tmp, "g1"), os.path.join(tmp, "g2")
        for d in (g1, g2):
            train.main(["--config", v2tiny, "--seed", "1", "--timesteps", "256", "--run-dir", d])
        n1 = PPO.load(os.path.join(g1, "model.zip"), device="cpu")
        s1, s2 = n1.policy.state_dict(), PPO.load(os.path.join(g2, "model.zip"), device="cpu").policy.state_dict()
        gr = evaluate.main(["--run", g1, "--out-dir", os.path.join(tmp, "gpost")])
        gr2 = evaluate.main(["--run", g1, "--checkpoint", "128", "--out-dir", os.path.join(tmp, "gpost")])
        check("features_v2: reproducible training, window in the policy input, reload and checkpoint evaluate as during training",
              all((s1[k] == s2[k]).all() for k in s1) and "local" in n1.observation_space.spaces
              and summaries(gr) == json.load(open(os.path.join(g1, "train_summary.json")))["final_eval"]
              and summaries(gr2) == summaries(json.load(open(os.path.join(g1, "evals", "128.json"))))
              and gr["training_hash"] not in (fr["training_hash"], r["training_hash"]))
        ctx["tiny_features_v2_run"] = g1          # used by the replay area (removed with tmp afterwards)

        lptext = v2text.replace("[env]\n", "[env]\nlife_penalty = 250.0\n", 1)
        lptiny = os.path.join(tmp, "tiny_life_penalty.toml")
        open(lptiny, "w", encoding="utf-8").write(lptext)
        h1, h2 = os.path.join(tmp, "h1"), os.path.join(tmp, "h2")
        for d in (h1, h2):
            train.main(["--config", lptiny, "--seed", "1", "--timesteps", "256", "--run-dir", d])
        t1 = PPO.load(os.path.join(h1, "model.zip"), device="cpu").policy.state_dict()
        t2 = PPO.load(os.path.join(h2, "model.zip"), device="cpu").policy.state_dict()
        hr = evaluate.main(["--run", h1, "--out-dir", os.path.join(tmp, "hpost")])
        hr2 = evaluate.main(["--run", h1, "--checkpoint", "128", "--out-dir", os.path.join(tmp, "hpost")])
        check("life_penalty: reproducible training, reload and checkpoint evaluate as during training, own training_hash",
              all((t1[k] == t2[k]).all() for k in t1)
              and summaries(hr) == json.load(open(os.path.join(h1, "train_summary.json")))["final_eval"]
              and summaries(hr2) == summaries(json.load(open(os.path.join(h1, "evals", "128.json"))))
              and hr["training_hash"] != gr["training_hash"] and hr["eval_hash"] == gr["eval_hash"]
              and json.load(open(os.path.join(h1, "config.json")))["env"]["life_penalty"] == 250.0)

        if "after_training" in ctx:               # areas that need a trained run (e.g. replay) hook in here
            for fn in ctx["after_training"]:
                fn(ctx)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
