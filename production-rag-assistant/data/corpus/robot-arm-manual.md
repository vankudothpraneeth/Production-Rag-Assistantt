# Atlas-6 Robot Arm Operations Manual

## Overview

The Atlas-6 is a six-axis articulated robot arm with a 6 kilogram payload capacity and a 900 millimetre reach. It is designed for pick-and-place, machine tending, and inspection tasks in warehouse and light manufacturing cells.

## Powering On

To power on the Atlas-6, turn the base isolator switch to ON, wait for the controller status light to turn solid green, then press the teach pendant enable button. The boot sequence takes approximately 45 seconds and ends with a joint calibration check.

## Joint Limits

Each Atlas-6 joint has software limits set at 170 degrees for joints one to three and 150 degrees for joints four to six. Exceeding a joint limit triggers a protective stop and requires operator acknowledgement on the teach pendant before motion resumes.

## Payload Configuration

Before running a new end effector, enter its mass and centre of gravity in the payload configuration screen. Incorrect payload settings cause path deviation and can trigger torque limit faults during high-speed moves.

## Emergency Stop

Pressing any emergency stop button cuts drive power to all Atlas-6 joints within 100 milliseconds. To recover, twist the emergency stop button to release it, clear the cell, and press the reset button on the controller cabinet.

## Speed Override

The speed override slider scales programmed motion from 10 percent to 100 percent. During teach mode the override is capped at 25 percent so the operator can verify a new program safely at reduced speed.
