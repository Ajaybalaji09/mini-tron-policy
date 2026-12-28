# Mini TRON legs: simulation and walking policy

A MuJoCo model of a 3D-printed, six-servo pair of legs, and a neural network that makes it walk.

<img src="images/walk.jpg" width="900" alt="Six moments of the legs walking forwards in simulation">

> **Status: walks in simulation, not tested on a real robot.** It asks more of the knee motors than they can give for long. See [Results](#results).

The printable parts are in the companion repo, `mini-tron-cad`.

## Quick start

```bash
pip install -r requirements.txt
python3 play.py twin 0.2 0 0
```

This opens a window with the robot walking forwards at 0.2 m/s. The three numbers are forward (m/s), sideways (m/s) and turning (rad/s).

| Command | What it does |
| --- | --- |
| `python3 play.py twin 0 0 0.4` | Watch it turn |
| `python3 evaluate.py twin 8` | Score the controller on 256 varied robots, 8 CPU threads |
| `python3 train.py twin 60 8` | Train again, about 15 minutes on an RTX 4050 laptop. **Overwrites `twin_policy.pt`** |
| `python3 mini_tron/test_model.py` | Check the robot model |
| `python3 mini_tron/test_model.py view` | Robot on a stand, with a slider for each joint |

Training needs an NVIDIA GPU. Everything else runs without one.

## From simulation to the real robot

<img src="images/hanging.jpg" width="300" alt="The robot hanging on a rope from the hook behind its deck">

The robot has a hook for a safety rope, and the simulation has the same hook and rope. Work through these steps in order, and move on only when one passes.

| Step | On the real robot | Compare with |
| --- | --- | --- |
| 1. Zero and direction | Hanging, move one joint at a time by a few degrees | The joint table below |
| 2. Motor match | Hanging, move each joint 20° and back, and record the angles 50 times a second | `python3 mini_tron/test_model.py log` writes the same moves to `mini_tron/hang_log.csv` |
| 3. Controller in the air | Hanging, feet off the floor, wanted speed 0 | Smooth stepping, no shaking, servos under 50 °C |
| 4. Feet down | Feet on the floor, 1 to 3 cm of slack in the rope | `python3 play.py twin 0 0 0` |
| 5. Walk | Slowly forwards, with someone moving the rope along | `python3 play.py twin 0.1 0 0` |

**Step 2 matters most.** If the real joints answer slower or wobble more, change `KP`, `FRICTION` and `ARMATURE` in `export_sim.py`, export, and train again. Lower the torque first too (see [Results](#results)): this controller is not ready for steps 4 and 5.

Use the middle eye, elastic cord and at most 3 cm of slack. `python3 mini_tron/test_model.py hang` opens the hanging robot in a window.

## Results

Each row is 256 simulated robots for 20 seconds, or 10 seconds for pushes. Weight, friction, battery voltage, sensor noise and delay all vary.

| Task | Asked for | Did | Stayed up | Average (RMS) knee torque |
| --- | --- | --- | --- | --- |
| Stand | 0 | Steps on the spot | 100% | 1.19 N·m |
| Walk | 0.15 m/s | 0.14 m/s | 100% | 1.35 N·m |
| Walk fast | 0.30 m/s | 0.27 m/s | 100% | 1.57 N·m |
| Backwards | 0.10 m/s | 0.09 m/s | 100% | 1.25 N·m |
| Sideways | 0.10 m/s | 0.06 m/s | 100% | 1.22 N·m |
| Turn | 0.50 rad/s | 0.16 rad/s | 100% | 1.19 N·m |
| Push, 0.2 m/s | | | 100% | 1.21 N·m |
| Push, 0.4 m/s | | | 96% | 1.25 N·m |
| Push, 0.6 m/s | | | 50% | 1.31 N·m |

**What needs work before a real robot:**

- **Knee torque is too high.** The servo is rated for 0.98 N·m continuously, and even standing needs 1.19. The hip also goes over when walking (1.05 to 1.40). Real motors would overheat, and PLA parts soften near 55 °C.
- **It walks too crouched.** The knees stay bent 55° to 60°, and that is the likely cause of the high torque. Holding still on one leg already passes the continuous limit near 47°.
- **Steps are low.** Feet lift 8 mm at 0.15 m/s and 14 mm at 0.30 m/s, so small bumps would trip it.
- **Peaks hit the motor's limit** at about 2.7 N·m, which leaves no reserve.
- **Turning is weak,** at about a third of the speed asked for.

A second training round that punishes effort harder is the next step, and should push it to stand taller:

```bash
cp twin_policy.pt twin_policy_stage1.pt
RESUME=1 EFFORT=8 python3 train.py twin 60 8
```

This has not been tried on this robot yet.

## The robot

<img src="images/joints.png" width="720" alt="Front and side view with the roll, hip and knee joints and the main sizes">

Frames: x forward, y left, z up. All joints at zero means straight legs.

| # | Joint | Positive means | Range |
| --- | --- | --- | --- |
| 0, 3 | `L_roll`, `R_roll` | Leg outwards | −10° to 40° |
| 1, 4 | `L_hip`, `R_hip` | Leg swings backwards | −25° to 55° |
| 2, 5 | `L_knee`, `R_knee` | Knee bends | 0° to 100° |

It weighs 1.45 kg with its hanger and stands 327 mm high at the roll shafts. `mini_tron/numbers.json` lists the mass, centre of mass (mm) and inertia (g·cm²) of every link.

| Motor setting | Value | Source |
| --- | --- | --- |
| Stall / continuous torque | 2.94 / 0.98 N·m | Published for the 12 V servo |
| No-load speed | 45 rpm | Published |
| Position stiffness | 17 N·m/rad | **Assumed** |
| Dry friction | 0.05 N·m | **Assumed** |
| Rotor inertia at the joint | 0.012 kg·m² | **Assumed** |
| Battery and electronics | 300 g, middle of the deck | **Assumed** |

Measure these on your own servo and battery before trusting the controller on hardware.

`mini_tron.urdf` is the same robot for other simulators; keep `meshes/` beside it. It passes ROS's `check_urdf` and matches the MuJoCo model within 0.2%, but has not been run in Gazebo, Isaac or PyBullet.

## The controller

A small neural network, trained with PPO, runs 50 times a second.

| | |
| --- | --- |
| **Sees** | Body turn rate, gravity direction, wanted speed, joint angles and speeds, its last six outputs and a step clock: 29 numbers, for the last 5 steps |
| **Sets** | Six joint targets around the standing pose |
| **Target angle** | Standing pose + output × 0.25 rad (roll) or 0.45 rad (hip, knee), kept inside the joint range |
| **Step clock** | One full left-right cycle every 0.5 s |

On a real robot it needs a motion sensor (gyro and tilt) and the servo positions. It uses no camera or foot sensors.

## Files

| File | What it is |
| --- | --- |
| `twin_policy.pt` | The trained controller |
| `results_twin.json`, `run_twin.json` | The scores above and one recorded run |
| `train.py`, `evaluate.py`, `play.py` | Train, score, watch |
| `robots.py` | Robot settings; also has two comparison robots, `tron` and `bolt` |
| `mini_tron/` | Robot model, meshes, model checks and the joint drawing script |

Don't edit the model by hand. Change `export_sim.py` in `mini-tron-cad`, export again, then retrain.

## Credits

The servo shapes in `mini_tron/meshes` come from [Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini), Apache License 2.0 (`LICENSE-open-duck-mini.txt`).
