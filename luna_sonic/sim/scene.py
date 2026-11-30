"""Parametric MJCF scene: a simplified six-axis arm and parallel-jaw gripper.

This is an original primitive-geometry model, not a calibrated commercial arm.
All lengths are metres, masses kg, angles radians. No external assets required.
"""
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class SceneConfig:
    table_height: float = 0.45
    object_x: float = 0.42
    object_y: float = 0.08
    object_half_size: float = 0.022
    object_mass: float = 0.08
    object_friction: float = 1.2
    lift_height: float = 0.16
    timestep: float = 0.002

    def __post_init__(self):
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("scene values must be finite numbers")
        limits = {"table_height": (0.3, 0.8), "object_x": (0.28, 0.50),
                  "object_y": (-0.18, 0.18), "object_half_size": (0.018, 0.030),
                  "object_mass": (0.02, 0.20), "object_friction": (0.3, 2.0),
                  "lift_height": (0.10, 0.20), "timestep": (0.001, 0.004)}
        for name, (lo, hi) in limits.items():
            if not lo <= getattr(self, name) <= hi:
                raise ValueError(f"{name} must be in [{lo}, {hi}]")

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("scene must be an object")
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown scene fields: {sorted(unknown)}")
        return cls(**values)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def make_xml(c: SceneConfig) -> str:
    h, s = c.table_height, c.object_half_size
    return f'''<mujoco model="MJZ_six_axis_grasp">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{c.timestep}" integrator="implicitfast" gravity="0 0 -9.81"
          iterations="60" cone="elliptic"/>
  <visual><global offwidth="960" offheight="720"/><headlight ambient="0.4 0.4 0.4"/></visual>
  <default>
    <joint damping="2" armature="0.02"/>
    <geom friction="1.2 0.005 0.0001" solref="0.008 1" solimp="0.95 0.99 0.001"/>
    <default class="arm">
      <geom type="capsule" size="0.025" rgba="0.78 0.82 0.88 1" density="700"
            contype="2" conaffinity="1"/>
    </default>
    <default class="finger">
      <joint type="slide" range="0 0.045" damping="2" armature="0.002"/>
      <geom type="box" size="0.014 0.008 0.045" pos="0 0 0.045" mass="0.06"
            rgba="0.14 0.19 0.25 1" contype="2" conaffinity="1" condim="4"/>
    </default>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.18 0.22 0.28" rgb2="0.22 0.26 0.32"/>
    <material name="floor" texture="grid" texrepeat="4 4" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.5 2.5" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <camera name="overview" pos="1.3 -1.5 1.35" xyaxes="0.75 0.66 0 -0.30 0.34 0.89"/>
    <geom name="floor" type="plane" size="2 2 0.1" material="floor"/>
    <geom name="table" type="box" pos="0.32 0 {h-0.025}" size="0.55 0.40 0.025"
          rgba="0.50 0.39 0.28 1"/>
    <geom type="box" pos="0.0 -0.30 {h/2}" size="0.025 0.025 {h/2}" rgba="0.2 0.2 0.2 1"/>
    <geom type="box" pos="0.7 0.30 {h/2}" size="0.025 0.025 {h/2}" rgba="0.2 0.2 0.2 1"/>
    <body name="base" pos="0 0 {h}">
      <geom type="cylinder" size="0.065 0.055" pos="0 0 0.055" rgba="0.18 0.24 0.32 1"/>
      <body name="yaw" pos="0 0 0.14" gravcomp="1">
        <joint name="j0" axis="0 0 1" range="-2.9 2.9"/>
        <geom type="sphere" size="0.045" mass="0.3" rgba="0.24 0.42 0.70 1" contype="2" conaffinity="1"/>
        <body name="upper" gravcomp="1" childclass="arm">
          <joint name="j1" axis="0 1 0" range="-2.6 2.6"/>
          <geom fromto="0 0 0 0.28 0 0"/>
          <body name="forearm" pos="0.28 0 0" gravcomp="1">
            <joint name="j2" axis="0 1 0" range="-2.8 2.8"/>
            <geom fromto="0 0 0 0.25 0 0"/>
            <body name="wrist1" pos="0.25 0 0" gravcomp="1">
              <joint name="j3" axis="1 0 0" range="-3.0 3.0"/>
              <geom fromto="0 0 0 0.06 0 0" size="0.022"/>
              <body name="wrist2" pos="0.06 0 0" gravcomp="1">
                <joint name="j4" axis="0 1 0" range="-2.8 2.8"/>
                <geom fromto="0 0 0 0.06 0 0" size="0.021"/>
                <body name="wrist3" pos="0.06 0 0" gravcomp="1">
                  <joint name="j5" axis="1 0 0" range="-3.0 3.0"/>
                  <geom fromto="0 0 0 0.04 0 0" size="0.020"/>
                  <body name="gripper" pos="0.04 0 0" quat="0.70710678 0 0.70710678 0" gravcomp="1">
                    <geom name="palm" type="box" size="0.035 0.067 0.015" mass="0.18" rgba="0.24 0.42 0.70 1"/>
                    <site name="tcp" pos="0 0 0.09" size="0.005" rgba="0 1 0 0.4"/>
                    <body name="left_finger" pos="0 0.008 0.02" gravcomp="1" childclass="finger">
                      <joint name="finger_l" axis="0 1 0"/>
                      <geom name="finger_l_pad"/>
                    </body>
                    <body name="right_finger" pos="0 -0.008 0.02" gravcomp="1" childclass="finger">
                      <joint name="finger_r" axis="0 -1 0"/>
                      <geom name="finger_r_pad"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="object" pos="{c.object_x} {c.object_y} {h+s+0.001}">
      <freejoint name="object_free"/>
      <geom name="object_geom" type="box" size="{s} {s} {s}" mass="{c.object_mass}"
            rgba="0.95 0.40 0.13 1" friction="{c.object_friction} 0.005 0.0001" condim="4"
            contype="1" conaffinity="3"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a0" joint="j0" kp="700" kv="65" forcerange="-100 100"/>
    <position name="a1" joint="j1" kp="700" kv="65" forcerange="-100 100"/>
    <position name="a2" joint="j2" kp="500" kv="45" forcerange="-80 80"/>
    <position name="a3" joint="j3" kp="180" kv="15" forcerange="-30 30"/>
    <position name="a4" joint="j4" kp="180" kv="15" forcerange="-30 30"/>
    <position name="a5" joint="j5" kp="120" kv="10" forcerange="-20 20"/>
    <position name="grip_l" joint="finger_l" kp="400" kv="8" ctrlrange="0 0.045" forcerange="-15 15"/>
    <position name="grip_r" joint="finger_r" kp="400" kv="8" ctrlrange="0 0.045" forcerange="-15 15"/>
  </actuator>
</mujoco>'''
