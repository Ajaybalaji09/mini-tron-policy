# Mini TRON legs: simulation and walking policy

A MuJoCo model of a 3D-printed, six-servo pair of legs, and a neural network that makes it walk.

<img src="images/stand_walk.jpg" width="900" alt="Six moments of the legs walking forwards in simulation">

> **Status: stands and walks in simulation. The robot has not been built yet.** The servo behaviour comes from published measurements, not from this robot's own servos. See [Results](#results).

The printable parts are in the companion repo, `mini-tron-cad`.

## Quick start

```bash
pip install -r requirements.txt
python3 play_tasks.py twin_stand_walk.pt 0.15 0 0
```

This opens a window with the robot walking forwards at 0.15 m/s. The three numbers are forward (m/s), sideways (m/s) and turning (rad/s).

| Command | What it does |
| --- | --- |
| `python3 play_tasks.py twin_stand_walk.pt 0 0 0` | Watch it stand |
| `python3 play_tasks.py twin_stand_walk.pt 0 0 0.5` | Watch it turn |
| `python3 play_tasks.py twin_stand_walk.pt 0.15 0 0 walk.gif` | Save a 10 s clip instead of opening a window |
| `python3 evaluate_tasks.py twin_stand_walk.pt --switch twin_stand_walk.pt` | Score the controller on 256 varied robots per test |
| `python3 mini_tron/test_model.py` | Check the robot model |
| `python3 mini_tron/test_model.py view` | Robot on a stand, with a slider for each joint |

Training needs an NVIDIA GPU. Everything else runs without one.

## Which controller to use

| File | Use it for |
| --- | --- |
| **`twin_stand_walk.pt`** | **Standing, walking and switching between them. Start here.** |
| `twin_stand.pt` | Standing only: lowest motor load, slightly better against pushes |
| `twin_walk.pt` | Walking only: turns better |
| `twin_policy.pt` | The first controller, kept for comparison. Often falls with realistic servos |

Don't switch between `twin_walk.pt` and `twin_stand.pt` while the robot is moving: up to 20% of simulated robots fell within a minute of doing that. The combined controller stayed up in 99.6% to 100%.

## Results

`twin_stand_walk.pt` on 256 simulated robots per test, for 20 seconds, or 10 seconds for pushes and 60 for switching. Weight, friction, servo strength, sensor noise and delay all vary. Torque is the average (RMS) over the test; the servo is rated for 0.98 N·m continuously.

| Task | Asked for | Did | Stayed up | Hip torque | Knee torque |
| --- | --- | --- | --- | --- | --- |
| Zero speed | 0 | Small steps on the spot | 100% | 0.60 N·m | 0.83 N·m |
| Walk | 0.15 m/s | 0.13 m/s | 100% | 0.77 N·m | 0.92 N·m |
| Walk fast | 0.30 m/s | 0.26 m/s | 99.6% | **1.05 N·m** | **1.03 N·m** |
| Backwards | 0.10 m/s | 0.05 m/s | 100% | 0.58 N·m | 0.79 N·m |
| Sideways | 0.10 m/s | 0.07 m/s | 100% | 0.61 N·m | 0.84 N·m |
| Turn | 0.50 rad/s | 0.31 rad/s | 100% | 0.64 N·m | 0.84 N·m |
| Push, 0.4 m/s | | | 94.5% | 0.67 N·m | 0.87 N·m |
| Push, 0.6 m/s | | | 51% | 0.73 N·m | 0.92 N·m |
| Walk 5 s at 0.2 m/s, stand 5 s, repeat | | | 100% | 0.75 N·m | 0.88 N·m |

The first controller, `twin_policy.pt`, on the same servo model stays up in 82% of tests at 0.15 m/s, 63% at 0.30 m/s and 15% after a 0.6 m/s push. It scored 100%, 100% and 50% on the older, more forgiving servo settings.

**Know the limits:**

- **Standing is not motionless.** The robot takes small steps and drifts about 1.5 m per minute. Two round feet only support it along a line, so it tips forwards or backwards if it stops. Small flat foot pads may fix this; they have not been tried on this robot.
- **Start with the step clock running.** Starting from a dead stop in standing mode, about 5% fall in the first 3 seconds. `play_tasks.py` runs the clock for 1 second first.
- **Stay near 0.15 m/s.** At 0.30 m/s the hip and knee go over their continuous rating. Even at 0.15 m/s, about half of the robots have one motor slightly over.
- **Strong pushes** still knock it over about half the time.
- **Each controller was trained once,** so training again may give somewhat different scores.

## Before building

Design changes are cheapest now. In order of value:

1. **Test one servo first.** Fix one 12 V, 30 kg·cm STS3215 to a table, add an arm with a known weight, move it 20° and back, and record the angle 50 times a second. Put the measured values in `SERVO` in `train_tasks.py`, then train again.
2. **Weigh the battery and electronics.** The model assumes 300 g.
3. **Try design changes in simulation before printing** the feet and legs: foot pads, less weight, leg length and stance width.

These servos limit their own acceleration by default, too slowly for this gait. The [servo measurements](https://bam.readthedocs.io/en/latest/usage/actuators.html) say to write 0 to register 85 and then to register 41 after every power-up. Confirm this on your own servo.

## From simulation to the real robot

<img src="images/hanging.jpg" width="300" alt="The robot hanging on a rope from the hook behind its deck">

The robot has a hook for a safety rope, and the simulation has the same hook and rope. Work through these steps in order, and move on only when one passes.

| Step | On the real robot | Compare with |
| --- | --- | --- |
| 1. Zero and direction | Hanging, move one joint at a time by a few degrees | The joint table below |
| 2. Motor match | Hanging, move each joint 20° and back, and record the angles 50 times a second | `python3 mini_tron/test_model.py log` writes the same moves to `mini_tron/hang_log.csv` |
| 3. Controller in the air | Hanging, feet off the floor, wanted speed 0 | Smooth stepping, no shaking, servos under 50 °C |
| 4. Feet down | Feet on the floor, 1 to 3 cm of slack in the rope | `python3 play_tasks.py twin_stand_walk.pt 0 0 0` |
| 5. Walk | Slowly forwards, with someone moving the rope along | `python3 play_tasks.py twin_stand_walk.pt 0.1 0 0` |

**Step 2 matters most.** If the real joints answer differently, change `SERVO` in `train_tasks.py` and train again. `hang_log.csv` still uses the older servo values in `mini_tron.xml`, so expect the real joints to move less freely than it shows.

There is no program for running the controller on the robot yet.

Use the middle eye, elastic cord and at most 3 cm of slack. `python3 mini_tron/test_model.py hang` opens the hanging robot in a window.

## The robot

<img src="images/joints.png" width="720" alt="Front and side view with the roll, hip and knee joints and the main sizes">

Frames: x forward, y left, z up. All joints at zero means straight legs.

| # | Joint | Positive means | Range |
| --- | --- | --- | --- |
| 0, 3 | `L_roll`, `R_roll` | Leg outwards | −10° to 40° |
| 1, 4 | `L_hip`, `R_hip` | Leg swings backwards | −25° to 55° |
| 2, 5 | `L_knee`, `R_knee` | Knee bends | 0° to 100° |

It weighs 1.45 kg with its hanger and stands 327 mm high at the roll shafts. `mini_tron/numbers.json` lists the mass, centre of mass (mm) and inertia (g·cm²) of every link.

Two sets of servo values are in use. The new controllers train and are scored on the measured ones.

| Motor setting | `mini_tron.xml`, URDF | `train_tasks.py` | Source of the second |
| --- | --- | --- | --- |
| Stall / continuous torque | 2.94 / 0.98 N·m | same | Published for the 12 V servo |
| Fastest target movement | no limit | 4.93 rad/s | Measured |
| Position stiffness | 17 N·m/rad | 18.2 N·m/rad | Measured, at servo setting P = 16 |
| Dry friction | 0.05 N·m | 0.10 to 0.30 N·m | Measured 0.15 to 0.20, widened |
| Rotor inertia at the joint | 0.012 kg·m² | 0.018 to 0.035 kg·m² | Measured 0.023 to 0.028, widened |
| Battery and electronics | 300 g, middle of the deck | same | **Assumed** |

"Measured" means by the [Rhoban BAM](https://github.com/Rhoban/bam) project on its own 12 V STS3215, not on this robot. Its friction value sits at the edge of the range it was fitted in, so treat it as approximate.

`mini_tron.urdf` is the same robot for other simulators; keep `meshes/` beside it. It passes ROS's `check_urdf` and matches the MuJoCo model within 0.2%, but has not been run in Gazebo, Isaac or PyBullet.

## The controller

A small neural network, trained with PPO, runs 50 times a second. The design follows what LimX published for its TRON1 point-foot robot: a longer sensor history and a second small network that estimates body speed.

| | |
| --- | --- |
| **Sees** | Body turn rate, gravity direction, wanted speed, joint angles and speeds, its last six outputs and a step clock: 29 numbers, for the last 10 steps |
| **Estimates** | Body speed, height and which feet are on the floor |
| **Sets** | Six joint targets around the standing pose |
| **Target angle** | Standing pose + output × 0.25 rad (roll) or 0.45 rad (hip, knee), kept inside the joint range |
| **Step clock** | One full left-right cycle every 0.34 s. Both clock inputs are 0 in standing mode |

On a real robot it needs a motion sensor (gyro and tilt) and the servo positions. It uses no camera or foot sensors.

`twin_policy.pt` is simpler: 5 steps of history, no estimator and a 0.5 s clock.

## Training

These commands repeat the training of the final controllers. Results go to `runs/`, and the `twin_*.pt` files are never overwritten.

```bash
W="period=.34 period_var=.06 swing_h=.018 swing_s=.0001 contact=1.2 land=2 heat=1 heat_at=.5"

# 1. walk (twin_walk.pt)
python3 train_tasks.py walk --steps 150 --out walk --set $W vel=3

# 2. add standing to the walker (twin_stand_walk.pt)
python3 train_tasks.py both --steps 120 --out stand_walk --init runs/walk.pt --set $W vel=4 push=.8 p_stand=.35

# standing only (twin_stand.pt)
python3 train_tasks.py stand --steps 100 --out stand1 --set land=2
python3 train_tasks.py stand --steps 80 --out stand --init runs/stand1.pt --set land=2 heat=1 heat_at=.5 push=.8
```

`--steps` is in millions. On an RTX PRO 4500 and a 36-core CPU, step 1 took 23 minutes and step 2 took 17, with other runs sharing the machine. Each run uses about 2 GB of memory.

While it trains, watch `life` (average seconds before a fall, at most 20) and `ramp` (how much of the full penalties is switched on).

What made the difference:

- **Realistic servos.** The first controller only looked stable because the assumed servos were too good.
- **A faster step clock.** The robot ignored a 0.5 s cycle and stepped at its own, faster pace. It follows 0.34 s exactly.
- **A limit on motor heating,** applied to the hottest joint over 1 second.
- **Walk first, then add standing.**

`train.py`, `evaluate.py` and `play.py` are the first version. `python3 train.py twin 60 8` **overwrites `twin_policy.pt`**.

## Files

| File | What it is |
| --- | --- |
| `twin_stand_walk.pt`, `twin_stand.pt`, `twin_walk.pt` | The trained controllers |
| `twin_stand_walk_scores.json` | The scores above |
| `train_tasks.py`, `evaluate_tasks.py`, `play_tasks.py` | Train, score, watch |
| `twin_policy.pt`, `results_twin.json`, `run_twin.json` | The first controller, its scores on the older servo values, and one recorded run |
| `train.py`, `evaluate.py`, `play.py` | Scripts for the first controller; the new ones build on them |
| `robots.py` | Robot settings; also has two comparison robots, `tron` and `bolt` |
| `mini_tron/` | Robot model, meshes, model checks and the joint drawing script |

Don't edit the model by hand. Change `export_sim.py` in `mini-tron-cad`, export again, then retrain.

## Credits

The servo shapes in `mini_tron/meshes` come from [Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini), Apache License 2.0 (`LICENSE-open-duck-mini.txt`).

The servo measurements come from [Rhoban BAM](https://github.com/Rhoban/bam), Apache License 2.0.
