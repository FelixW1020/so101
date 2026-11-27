# write_name (planned)

The follower writes a name with a pen. No training: a single-stroke font gives the pen paths,
inverse kinematics (SO-101 URDF) turns them into joint angles.

Plan:
1. Letters -> strokes (Hershey single-stroke font), scaled to ~3-4 cm letters.
2. Paper position: with torque off, touch the pen to 3 paper corners; record them by forward kinematics.
3. Strokes -> joint angles with IK; lift the pen ~1 cm between strokes.
4. Run in stages: `preview` (plot only) -> `air` (3 cm above the paper) -> `paper`.
5. Pen held in the gripper, wrapped in foam so it gives slightly on contact.
