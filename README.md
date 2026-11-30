<div align="center">

# 🦾 UMI in MuJoCo

### A simulated Franka arm learns to pick up a cup and place it on a saucer.
**The full story: what worked, what failed, and exactly how to pick it up from here.**

<br>

![Success](https://img.shields.io/badge/success-82.5%25-2ea44f?style=for-the-badge)
![Episodes](https://img.shields.io/badge/episodes-495%20%2F%20600-0969da?style=for-the-badge)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.2.3-f0883e?style=for-the-badge)
![Python](https://img.shields.io/badge/python-3.9-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-simulation%20only-8b949e?style=for-the-badge)

<br>

<table>
<tr>
<td align="center"><img src="assets/seed1000.gif" width="300"><br><sub>seed 1000</sub></td>
<td align="center"><img src="assets/seed1024.gif" width="300"><br><sub>seed 1024</sub></td>
<td align="center"><img src="assets/seed1059.gif" width="300"><br><sub>seed 1059</sub></td>
</tr>
</table>
<sub>Three different random layouts, all successes of the final controller.</sub>

<br>

[Overview](#overview) · [Start here](#start-here) · [Results](#results) · [Quick start](#quick-start) · [Journey](#our-journey) · [Lessons](#mistakes-and-lessons) · [Repo map](#repository-map) · [Next steps](#what-to-do-next) · [Hardware](#toward-real-hardware) · [Handover](#handover-status)

<br>

<table>
<tr>
<td align="center"><h2>82.5%</h2><sub>final success rate<br>495 of 600 episodes<br>five test sets</sub></td>
<td align="center"><h2>60% → 78%</h2><sub>from one small fix<br>same 120 seeds</sub></td>
<td align="center"><h2>about 1 / 60</h2><sub>without the two<br>hand-tuned offsets</sub></td>
<td align="center"><h2>1,800</h2><sub>scripted demos<br>used for training</sub></td>
</tr>
</table>

<sub>Reading time: about 10-15 minutes · Last updated: 30 Nov 2026</sub>

</div>

---

## Overview

We trained [UMI](https://umi-gripper.github.io/) (a diffusion-policy robot controller) inside a MuJoCo simulation to pick up a cup and put it on a saucer. Then we spent weeks finding out why it only half worked.

1. 🎓 **The policy learns the demos almost perfectly**, yet when it controls the robot on its own it fails about 59 times out of 60.
2. 🩹 **Two hand-tuned offsets rescue it**: +12 mm sideways and +12 mm up on the hand target. Why they are needed is **unknown**. This is the biggest open question.
3. 🎯 **One small change made the real difference.** Removing the upward offset *only during the final descent and grasp* took success from 60% to 78% on the same seeds, and to **82.5% over five test sets**.
4. 🚫 **Most other ideas did nothing**: retraining, extra data, retries, gates, finger changes. We list them so you do not repeat them.
5. 📦 **Everything is here**: code, the logs behind every number, saved training settings, the trained model, and our mistakes.

> [!IMPORTANT]
> This is **simulation only**. Nothing here has been tested on a real robot. See [Toward real hardware](#toward-real-hardware) and the full [hardware guide](HARDWARE_DEPLOYMENT.md).

**Evidence labels used below:** *measured* = a number a real run printed · *likely* = reasoning we believe but did not prove · *unknown* = we do not know.

---

## Start here

Pick the line that matches what you want to do.

| I want to... | Go to |
|---|---|
| **See the robot work** | [Videos](#videos) |
| **Re-run our result** | [Quick start](#quick-start) |
| **Understand why it works** | [How the final controller works](#how-the-final-controller-works) and [Journey](#our-journey) |
| **Avoid repeating our mistakes** | [Mistakes and lessons](#mistakes-and-lessons) and [Dead ends](#dead-ends-do-not-retry) |
| **Improve the result** | [What to do next](#what-to-do-next) |
| **Move to a real robot** | [HARDWARE_DEPLOYMENT.md](HARDWARE_DEPLOYMENT.md) |
| **Check what is finished and what is still open** | [Handover status](#handover-status) |

---

## The task

| | |
|---|---|
| **Goal** | Pick up the cup, place it on the saucer, let go without disturbing it, move away without pushing it |
| **Success means** | Cup within 3 cm of the saucer centre, resting on top, upright, and no longer held |
| **Simulator** | MuJoCo, Franka Panda arm with a wrist camera. Cup radius 2.5 cm, mass 0.1 kg. Layout is random every episode. Control at 50 Hz |
| **Training data** | 1,800 demonstrations from a scripted "expert" program (about 98-100% success) with random jitter and start poses |
| **Policy** | UMI diffusion U-Net (`DiffusionUnetTimmPolicy`, DDIM), 224 px images, no augmentation, batch 8, 10 epochs x 2,500 steps. Encoder is trained, not frozen |
| **Controller input** | Gripper width and hand pose only. **No simulator ground truth** (used only for diagnosis and scoring) |
| **Hardware used** | One Ubuntu PC, RTX 3050 8 GB, which is why the batch size is only 8 |

```mermaid
flowchart LR
    A["Scripted expert<br/>about 100% success"] -->|"1,800 demos"| B[("Dataset<br/>cup_sim_v2.zarr.zip")]
    B -->|"UMI train.py<br/>10 epochs"| C["Diffusion policy<br/>final_policy.ckpt"]
    C --> D["Controller<br/>+12 mm sideways, +12 mm up<br/>grasp-phase fix"]
    D --> E["MuJoCo<br/>Franka and cup"]
    E -->|"success check"| F{{"495 / 600 = 82.5%"}}
```

---

## Results

All numbers are *measured*. Noise is about ±5 episodes out of 120. A gap of 10 or more is meaningful, and it should repeat on other seed sets.

### How we climbed (same 120 seeds, 1000-1119, unless noted)

```text
No offsets, no fix          █░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  1 / 60    (~2%)
Offsets, old behaviour      ████████████████████████░░░░░░░░░░░░░░░░  72 / 120  (60%)
Half nudge during grasp     ██████████████████████████████░░░░░░░░░░  91 / 120  (76%)
Fix: no nudge during grasp  ███████████████████████████████░░░░░░░░░  94 / 120  (78%)
Final, five test sets       █████████████████████████████████░░░░░░░  495 / 600 (82.5%)
```

Before all this, the policy alone scored about 25-35% on early test seeds, while the scripted expert scored about 100%.

### Final result: five test sets

| Seeds | Success | Log |
|---|---|---|
| 1000-1119 | 94/120 (78%) | [`results/logs/fresh_zg0.txt`](results/logs/fresh_zg0.txt) |
| 2000-2119 | 87/120 (72.5%) | [`results/logs/xb_0.012.txt`](results/logs/xb_0.012.txt) |
| 3000-3119 | 100/120 (83%) | [`results/logs/xc_0.012_3000.txt`](results/logs/xc_0.012_3000.txt) |
| 4000-4119 | 108/120 (90%) | [`results/logs/xc_0.012_4000.txt`](results/logs/xc_0.012_4000.txt) |
| 30000-30119 (clean) | 106/120 (88%) | [`results/logs/clean_30000.txt`](results/logs/clean_30000.txt) |
| **Total** | **495/600 (82.5%)** | |

Sets swing a lot (72% to 90%), so quote **"about 80%" with the spread**, never one number.

> [!NOTE]
> **How independent are these sets?** The fix and the offset values were first chosen on other seeds (160-279). None of these five sets overlap the layouts the policy was trained on (training seeds start at 5000). However, seeds 2000, 3000 and 4000 were later also used to compare sideways-offset values (see below), so treat them as confirmation sets, not perfectly untouched ones. Seeds 30000-30119 were run once, after every setting was frozen, and nothing was tuned on them, so that set is the one clean test (106/120 = 88%).

<details>
<summary><b>The sideways offset has a narrow sweet spot</b> (click to open)</summary>

<br>

Successes out of 120 episodes per set, with the grasp fix on:

| `--xbias` | Seeds 2000 | Seeds 3000 | Seeds 4000 |
|---|---|---|---|
| 0.004 | 51 | | |
| 0.006 | 83 | | |
| 0.008 | 96 | 101 | 96 |
| **0.012 (kept)** | 87 | 100 | 108 |
| 0.016 | 54 | | |

0.008 and 0.012 tie overall (293 vs 295 of 360). Both ends of the range collapse, so the sweet spot is real.

</details>

### Why the remaining runs fail

```mermaid
pie showData title Why 26 of 120 runs failed (seeds 1000-1119)
    "Slipped out of closed grip" : 11
    "Released on saucer, then knocked off" : 7
    "Never lifted" : 5
    "Released far from saucer" : 2
    "Saucer pushed away" : 1
```

The cup was lifted above 6 cm in 115 of 120 episodes, so grasping works most of the time. Failures depend on the layout, not luck: re-running a seed fails on nearly the same ones.

---

## Videos

Full-length clips of the final controller (they include the release and the retreat). Each seed is a different random layout.

| Seed | Clip |
|---|---|
| 1000 | [seed1000_success.mp4](results/videos/seed1000_success.mp4) |
| 1002 | [seed1002_success.mp4](results/videos/seed1002_success.mp4) |
| 1004 | [seed1004_success.mp4](results/videos/seed1004_success.mp4) |
| 1024 | [seed1024_success.mp4](results/videos/seed1024_success.mp4) |
| 1059 | [seed1059_success.mp4](results/videos/seed1059_success.mp4) |

---

## How the final controller works

The policy outputs a target position for the hand. Our controller adds two fixed offsets, then floors the height:

```text
target   = policy output
height   = max(target.z, 27 mm) + 12 mm      # floor first, then the upward offset
sideways = target.x + 12 mm
```

Because the floor is applied **before** the upward offset, the hand could **never be commanded below 39 mm** (27 + 12). The cup centre is at 30 mm and our scripted expert grasps at about 35 mm.

> [!TIP]
> **The fix** (`--zbias_grasp 0.0`): while the hand is below 8 cm with the gripper open, and until a grasp is detected, the upward offset is replaced by zero. After the grasp it ramps back to 12 mm over 30 steps. The median grasp height dropped to 23 mm, and 109 of 120 grasps were below 38 mm. That "the fingers were too high on the cup" is the *likely* reason it works; the result itself is measured.

---

## The model

| | |
|---|---|
| **Total size** | 171,273,610 parameters (about 171 million) |
| Image part | 85,799,424 (about 86 M). A pretrained CLIP ViT-B/16 (`vit_base_patch16_clip_224.openai`), trained, not frozen |
| Decision part | 85,474,186 (about 85 M). The diffusion U-Net that outputs the actions |
| It looks at | the last 2 steps of images and hand data |
| Plans / carries out | 16 steps ahead / 8 per decision |
| Diffusion steps | 50 in training, 16 when running |
| File | `final_policy.ckpt`, 1.3 GB |
| GPU memory while running | about 1 GB (477 to 1,518 MiB peak, read from `nvidia-smi` during evaluation) |
| Training time | about 4 hours on one RTX 3050 (measured on two later runs with the same recipe; the original run's own record is gone) |
| Fingerprint (sha256) | `a8745da8cfc344b6857c80da3d7d7a7db3e2f9f0f93e9f9587ff0862adafddd8` |

---

## Quick start

> [!NOTE]
> Our layout was `~/umi_mujoco/`, with the UMI repo in `universal_manipulation_interface/`, this repo in `umi_release/`, and our scripts in `sim/umi_sim/`. The code uses `~/umi_mujoco/...` as its default paths, so keeping this layout saves you edits. Some saved configs and docs contain absolute paths from the original machine (`/home/iitgn/umi_mujoco/...`). They are records, not things you need to run.

<details open>
<summary><b>1. Set up the folders and software</b></summary>

<br>

You need Ubuntu, Python 3.9, torch 2.1.0 (CUDA 12.1 build), mujoco 3.2.3, and an NVIDIA GPU. The full package list is in [`env/requirements.txt`](env/requirements.txt).

```bash
# folders
mkdir -p ~/umi_mujoco/{sim/umi_sim,final_results,exp,data}
git clone https://github.com/ayushi2577/UMI---Cup-Arrangement-.git ~/umi_mujoco/umi_release
cp ~/umi_mujoco/umi_release/code/*.py ~/umi_mujoco/sim/umi_sim/

# UMI at the exact commit we used, plus our one change
git clone https://github.com/real-stanford/universal_manipulation_interface.git ~/umi_mujoco/universal_manipulation_interface
cd ~/umi_mujoco/universal_manipulation_interface
git checkout $(cat ~/umi_mujoco/umi_release/env/umi_repo_commit.txt)
git apply ~/umi_mujoco/umi_release/code/umi_repo_patch.diff

# Franka model (MuJoCo Menagerie, expected at sim/mujoco_menagerie/franka_emika_panda)
git clone https://github.com/google-deepmind/mujoco_menagerie.git ~/umi_mujoco/sim/mujoco_menagerie

# Python environment
python3.9 -m venv ~/umi_mujoco/umi_env
source ~/umi_mujoco/umi_env/bin/activate
pip install -r ~/umi_mujoco/umi_release/env/requirements.txt
```

Every new terminal, before anything else:

```bash
source ~/umi_mujoco/umi_env/bin/activate
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
```

> [!WARNING]
> These setup steps have **not yet been tested on a clean machine** (see [Handover status](#handover-status)). `requirements.txt` was exported from the lab PC and includes packages unrelated to this project, so a fresh install may need small fixes. Menagerie is not pinned to a commit.

</details>

<details open>
<summary><b>2. Get the trained model</b></summary>

<br>

```bash
cd ~/umi_mujoco/final_results
wget https://github.com/ayushi2577/UMI---Cup-Arrangement-/releases/download/v1.0/final_policy.ckpt
echo "a8745da8cfc344b6857c80da3d7d7a7db3e2f9f0f93e9f9587ff0862adafddd8  final_policy.ckpt" | sha256sum -c -
```

The file is 1.3 GB. The second command should print `final_policy.ckpt: OK`. If it does not, the download is damaged or it is a different model.

[Direct link: final_policy.ckpt (GitHub Release v1.0)](https://github.com/ayushi2577/UMI---Cup-Arrangement-/releases/download/v1.0/final_policy.ckpt)

</details>

<details open>
<summary><b>3. Reproduce the result (the final command)</b></summary>

<br>

Run from `~/umi_mujoco/sim/`:

```bash
CK=~/umi_mujoco/final_results/final_policy.ckpt
python umi_sim/eval_sim19.py --ckpt $CK --lead 6 --xbias 0.012 --zbias 0.012 --zbias_grasp 0.0 \
  --trace --retreat --xbias_mode pregrasp --glead 0 --rt_trig 0.055 --rt_full 0.078 --rt_back -0.10 \
  --n 120 --start_seed 1000 > ~/umi_mujoco/exp/NAME.txt 2>&1
grep -c '^GTX [0-9]* success' ~/umi_mujoco/exp/NAME.txt
```

- It takes about **7 minutes per 120 episodes**.
- Result lines appear **only when the run finishes**, so a count of 0 mid-run is normal.
- Repeat with `--start_seed 2000`, `3000`, `4000`, `30000` and expect roughly **87, 100, 108, 106** (within noise). Runs are not bit-for-bit reproducible.
- Add `--videos N --video_full` for full clips and `--reltrace` for a per-step csv.
- **A log with no episode lines means the run did not finish.** It is not a score of zero.

</details>

<details>
<summary><b>4. Reproduce the baselines</b></summary>

<br>

- **Old setting (60%):** the same command without `--zbias_grasp 0.0`, seeds 1000-1119. Expect about 72/120.
- **No offsets (about 1/60):** the same command with `--xbias 0 --zbias 0` (*likely* how we ran it; check `results/logs`).
- **Anything new:** use seeds **31000 and above**. Seeds 5000 to about 7000 are the layouts the policy was trained on, and seeds around 10000 and 20000 were used for the extra DAgger data. Earlier blocks were used for tuning or confirmation, and 30000-30119 was used once for the final clean test, so do not reuse it.

</details>

<details>
<summary><b>5. Retrain the policy</b></summary>

<br>

The original training command was not saved. These settings were recovered from the checkpoint itself ([`docs/final_policy_training_config.yaml`](docs/final_policy_training_config.yaml)): dataset `cup_sim_v2.zarr.zip`, batch 8, learning rate 0.0003, cosine schedule, 500 warmup steps, 10 epochs, 2,500 steps per epoch, encoder not frozen, no image augmentation. The command below is **rebuilt**: those settings are confirmed, the other flags are copied from our later DAgger runs. Run it from the UMI repo:

```bash
python train.py --config-name=train_diffusion_unet_timm_umi_workspace \
  task.dataset_path=<path>/cup_sim_v2.zarr.zip \
  dataloader.batch_size=8 val_dataloader.batch_size=8 dataloader.num_workers=2 val_dataloader.num_workers=1 \
  logging.mode=disabled training.rollout_every=100000 training.num_epochs=10 training.max_train_steps=2500 \
  training.max_val_steps=100 training.checkpoint_every=1 training.lr_scheduler=cosine training.lr_warmup_steps=500 \
  policy.obs_encoder.transforms=null checkpoint.topk.k=3
```

Training loss tells you little. **Judge a policy only by running it.**

</details>

<details>
<summary><b>6. Regenerate the demos</b> (8 GB, not included)</summary>

<br>

Run from `~/umi_mujoco/sim/`:

```bash
python umi_sim/record_demos_v2.py --out ~/umi_mujoco/sim_demos/cup_sim_v2.zarr --n 1800 --start_seed 5000
```

- It is resumable: re-run the same command and it continues.
- Our log shows the first 1,000 demos recorded this way with the default settings (jitter 0.03 m, 30% of episodes start from the default pose). The exact command for the remaining 800 was not saved.
- The script also needs the **official UMI dataset** (`--ref`, default `~/umi_mujoco/data/cup_in_the_wild.zarr.zip`, 17 GB) to copy its image compressor. Get it from the UMI project page.
- *Not recorded (TODO):* how the `.zarr` folder was packed into `cup_sim_v2.zarr.zip`, and what changed in `scene.py` on 2 Nov.
- Fingerprint of the original file: `sha256 5b65df58ffdad10aa69998302961284bb4c4d4e35466a71778d45011994e46c8`.

</details>

---

## Our journey

| When (2026) | What we did | What we learned | |
|---|---|---|---|
| Oct | Built the scene through setup notebooks. Recorded 1,800 expert demos. Trained on Colab, then on the lab PC. | The full pipeline works: scene, recording, training, evaluation. | ✅ |
| Late Oct - 4 Nov | First evaluations. | Policy alone 25-35% vs expert about 100%. Most failures at or after releasing the cup. | 🔎 |
| 5 Nov | Added a retreat after release (open, lift, back away) and tested its timing. | About 43% pooled. Retreat timing was not the cause (24-26/60 vs 28/60). | ❌ |
| 6 Nov | Tested offsets and gates. | Offsets are essential. Adding the 12 mm up-shift: 68/120 (57%) vs 51/120. Narrow sideways sweet spot (0.006: 19/120, 0.018: 37/120). Gates gave nothing. | 🔎 |
| 7 Nov | Forced the *expert* to grasp at different heights. Built DAgger (300 extra episodes from the policy's own situations). | Expert works at 28-40 mm, fails above about 45 mm. Policy failed more when closing high (36% below 45 mm, 71% at 55 mm or more). | 🔎 |
| 9-10 Nov | Retrained on DAgger data twice. | 63% and 66% on tuning seeds, 56% on held-out seeds. No real gain. | ❌ |
| 14 Nov | Checked how well the policy copies demos. | Very well: position error 0.58 cm vs 3.53 cm for "stay still". Imitation is not the problem. | 🔎 |
| 15 Nov | Tried arm-lag correction, retry-after-drop, and removing the up-shift at grasp only. | Lag correction 0/60. Retry: noise. **Removing the up-shift at grasp: 100/120 on tuning seeds.** | 🎯 |
| 19 Nov | Confirmed on four confirmation sets. Documented. | **389/480 = 81%.** | ✅ |
| 27 Nov | Handover re-run. The first attempt used seeds 5000-5119, which turned out to be training layouts (103/120, kept in `handover_5000.txt` for honesty). The first run on clean seeds 30000-30119 left an empty log (kept as `clean_30000_EMPTY_RUN.txt`, not counted). | Re-run on 30 Nov: **106/120 (88%)** on the clean seeds. All five sets: **495/600 = 82.5%**. | ✅ |

<sub>✅ milestone · 🔎 insight · ❌ no gain · 🎯 the breakthrough · ⏳ still open</sub>

---

## Mistakes and lessons

### Things we believed that turned out wrong

| We believed | Reality |
|---|---|
| The image encoder is frozen | Wrong, `freeze_encoder` is false |
| The sim-to-real gap explains the failures | Wrong, the demos come from this same simulator |
| The grip command dips and the cup slips | Refuted |
| The fingertip pads are too small | Not supported |
| DAgger data does not cover grasping and carrying | Wrong |
| Sideways offset 0.008 beats 0.012 | Only on one seed block. Overall they tie |
| Grasp height explains the remaining failures | Not supported (failures 39 mm vs successes 41 mm). An 8-episode comparison that suggested otherwise was a small-sample accident |
| Re-running a seed may end differently | Mostly it does not. The same seeds fail again |
| The finger-force column (`fn`) is evidence | Not reliable. Do not use it |

### Mistakes in how we worked

> [!WARNING]
> - **Tuning and judging on the same seeds.** Values chosen on tuning seeds were optimistic (83% there vs 78% on confirmation seeds). Always confirm on seeds you never used.
> - **Quoting one number.** One set said 78%. Five sets say 82.5%, ranging 72-90%.
> - **Big, expensive ideas first** (two retrains, DAgger rounds, gates) before looking closely at the moment of grasp. The real gain was a small controller change, not more training.
> - **Overstating causes.** We once wrote "about 35% of failures are because of the grasp" when the data only said "associated with".
> - **A "fresh" test that was not fresh.** Our first handover re-run used seeds 5000-5119, which are the layouts the training demos were recorded from. We caught it by reading the recording log and kept that log for honesty.
> - **Counting a run that never ran.** An empty log (no episode lines) is a failed run, not a score of 0/120. Always check that a log contains the expected number of episode lines before adding it to a total.

### Practical slips that cost time

- Forgetting `source umi_env/bin/activate`: `python` is not found and chained commands silently print nothing.
- Disk full while merging DAgger data (the merged file is 12 GB). Check free space first.
- Running two GPU jobs at once.
- Expecting results mid-run (they print only when the run ends).

### Habits that worked (keep them)

- Never overwrite a script: write a patch script that creates the next `eval_simNN.py`.
- Never modify the baselines, the checkpoint, the base dataset, or the frozen copies.
- Fixed seed blocks, never reused.
- Judge by success counts on identical seeds, and call something an improvement only if it clearly beats the noise.

---

## Dead ends: do not retry

| Idea | Result |
|---|---|
| Correcting for arm tracking lag (`--trackfix`) | ❌ 0/60 |
| Retry after a dropped cup (`--regrasp`) | ❌ 71 vs 68 of 120 (noise). None of 31 re-grasps succeeded |
| Frame mismatch between camera and controller | ❌ none found in the code |
| Longer training (80k steps) | ❌ no gain |
| More DAgger rounds | ❌ 63% / 66% / 56%. Never tried with the new grasp fix |
| Height gating, stillness gating, taller pads, friction, 4x gripper force, squeeze threshold | ❌ no gain |
| Changing the sideways offset again | ❌ ties across three seed sets |
| Switching to a flat or square object | ❌ not justified |

---

## Repository map

```text
.
├── README.md                    you are here
├── HARDWARE_DEPLOYMENT.md       map for moving to a real robot
├── assets/                      demo GIFs
├── code/
│   ├── eval_sim19.py            final evaluation (run this)
│   ├── eval_sim.py ... 18.py    evaluation history (each made by patching the previous)
│   ├── scene.py, env.py         the simulated world (UmiSimEnv)
│   ├── expert.py, expert2.py    scripted expert (expert2 made the demos)
│   ├── record_demos_v2.py       demo recording
│   ├── record_dagger.py, merge_dagger.py
│   ├── rt_summary.py            per-seed table from the per-step trace
│   ├── inspect_checkpoint.py    prints what is inside a checkpoint
│   ├── umi_repo_patch.diff      our one change inside UMI
│   ├── history/                 patch scripts make_eval_sim2 ... 14
│   └── diagnostics/             unpolished one-off investigations
├── docs/                        training configs, DAgger commands, comparison with the paper
├── env/                         requirements, Python version, UMI commit
└── results/
    ├── logs/                    the logs behind every number
    └── videos/                  success clips
```

| You want | Look at |
|---|---|
| **Evaluation (final)** | `code/eval_sim19.py` |
| Evaluation history | `code/eval_sim.py` ... `eval_sim19.py`, patch scripts `code/history/make_eval_sim2.py` ... `make_eval_sim14.py` and `code/make_eval_sim15.py` ... `make_eval_sim19.py` |
| **Training** | Not our own code. We use UMI's `train.py`. Command and settings: [Quick start, step 5](#quick-start) and `docs/final_policy_training_config.yaml` |
| The one change we made inside UMI | `code/umi_repo_patch.diff` (learning-rate scheduler horizon) |
| Simulation scene and environment | `code/scene.py`, `code/env.py` |
| Scripted expert and demo recording | `code/expert.py`, `code/expert2.py` (used for demos), `code/record_demos_v2.py` |
| DAgger experiments | `code/record_dagger.py`, `code/merge_dagger.py`, `docs/training_commands_dagger.txt` |
| Diagnostic scripts | `code/diagnostics/` (for example `expert_height_test.py`, `lead_trace.py`, `release_diag.py`) |
| Our comparison with the official UMI setup | `docs/official_vs_ours.md` |
| Saved training settings | `docs/final_policy_training_config.yaml`, `docs/training_configs/` |
| Trained model | Not in git (1.3 GB). [GitHub Release v1.0](https://github.com/ayushi2577/UMI---Cup-Arrangement-/releases/download/v1.0/final_policy.ckpt) |
| Earlier setup notebooks | Removed from the current tree, still in git history |

`eval_sim.py` and `eval_sim3.py` are untouched baselines. Never edit them. New ideas go in a new `eval_sim20.py`.

---

## What to do next

If you are picking this up, here is where we would start, most valuable first:

1. **Why does the policy need the offsets at all?** It copies demos almost perfectly, yet fails without them. Unexplained. Solving this properly matters more than any further tuning.
2. **Run a second clean confirmation.** Seeds 31000-31119 with the final command, so the result is checked on another set nobody has tuned on.
3. **Confirm the off-centre grip lead.** In a 60-episode trace, closing the gripper 10 mm or more off the cup centre went with high failure (7 of 11 failed vs 5 of 49 otherwise). The 10 mm line was chosen after looking at the data and n is small. Run new seeds with `--reltrace`, then `python umi_sim/rt_summary.py NAME.txt`.
4. **A crooked-grip check.** In the 7 carry failures the finger gap was already narrow (45-48 mm) as the cup left the table, against 49.4 mm normally. The robot could notice, put the cup down and retry *before* lifting. This differs from `--regrasp`, which only reacted after the cup had fallen.
5. **Fade the sideways offset just before closing,** so the hand lands closer to the cup centre. A gamble, since whole-run changes did not help.
6. **Try `--zbias_grasp 0.0` on the DAgger policies.** No retraining needed.
7. **Compare with the paper.** [`docs/official_vs_ours.md`](docs/official_vs_ours.md) lists where our recipe differs from UMI's (augmentation, training amount, data variety, soft fingers). The cheapest differences to test come first.

---

## Toward real hardware

> [!CAUTION]
> Everything below is opinion. Nothing in this repo was tested on a real robot.

👉 **Full guide: [HARDWARE_DEPLOYMENT.md](HARDWARE_DEPLOYMENT.md)**

UMI was built for real robots, and our controller uses only gripper width and hand pose, which a real robot can provide. But:

- Our model was trained on **simulated images from a scripted program**, not on real demonstrations. Putting it on a real robot will most likely fail (*likely*, never tested).
- The two offsets were tuned for **this** simulator and their cause is unknown. Expect to re-tune them, or better, find the real cause first.
- Camera images here are rendered at 224 px. Real cameras differ in lighting, colour and delay.
- Camera calibration, a robot interface and a real gripper do not exist in this repo.
- Real cups and tables have different friction and mass than ours.

**The realistic route** is UMI's own real-world pipeline for the hardware, with this repo as a reference and test bench. What carries over: the task definition, the success check, the evaluation method, the model interface, and the lessons above.

---

## Handover status

What is finished, and what is still open.

**Done and in this repo**

- [x] Code for the scene, expert, demo recording, DAgger, and every evaluation version
- [x] Logs behind every number in the results table
- [x] Success videos and demo GIFs
- [x] Saved training settings recovered from the checkpoint
- [x] Package list, Python version, and the exact UMI commit and patch
- [x] Trained model published as a GitHub Release, with its sha256 fingerprint
- [x] Hardware deployment guide and a comparison with the official UMI recipe
- [x] A written list of mistakes and dead ends

**Still open**

- [x] **Clean confirmation run** on seeds 30000-30119: 106/120 (88%), log in `results/logs/clean_30000.txt`
- [ ] **Check the model download** from a logged-out browser, and confirm the sha256 matches
- [ ] **Test the setup on a clean machine**, and trim `requirements.txt` if it fails
- [ ] **Save the datasets**: the 8 GB `cup_sim_v2.zarr.zip` if space allows, and a note on where to get the official 17 GB UMI dataset
- [ ] **Record how `cup_sim_v2.zarr.zip` was packed**, and what changed in `scene.py` on 2 Nov
- [ ] **Measure time per decision** and the spacing between planned steps (scripts are in `HARDWARE_DEPLOYMENT.md`, section 4)
- [ ] **Find which robots and grippers UMI's code supports** (commands in `HARDWARE_DEPLOYMENT.md`, section 8)
- [ ] **Back up the whole `~/umi_mujoco` folder** (DAgger data, experiment outputs, environment) before the lab PC is reused
- [ ] **Choose a license**

---

## Credits

Built on [UMI: Universal Manipulation Interface](https://umi-gripper.github.io/) (real-stanford/universal_manipulation_interface). Franka Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

**Authors and contact:** Ayushi Agrawal ([@ayushi2577](https://github.com/ayushi2577)) · Shivani Srivastava ([@shivanisrivastava-01](https://github.com/shivanisrivastava-01))

**License:** not yet decided. Until a `LICENSE` file is added, all rights are reserved by the authors.

<div align="center">
<sub>If something here is wrong or unclear, please open an issue. Every number in this README can be traced to a log in <code>results/logs/</code>.</sub>
</div>
