"""Run a six-joint ACT policy while the keyboard owns mobile-base input."""


class KeyboardBaseInput:
    """WASD/ZX input with one speed change per press, matching recording controls."""

    def __init__(self, invert_strafe=False):
        self.speed_index = 0
        self.held_speed_keys = set()
        self.invert_strafe = invert_strafe

    def __call__(self, pressed):
        pressed = set(pressed)
        held = ({"up"} if pressed & {"+", "="} else set()) | ({"down"} if "-" in pressed else set())
        self.speed_index = max(0, min(2, self.speed_index
            + int("up" in held - self.held_speed_keys) - int("down" in held - self.held_speed_keys)))
        self.held_speed_keys = held
        xy, theta = (0.1, 0.2, 0.3)[self.speed_index], (30.0, 60.0, 90.0)[self.speed_index]
        return {
            "x.vel": xy * (int("w" in pressed) - int("s" in pressed)),
            "y.vel": xy * (int("a" in pressed) - int("d" in pressed)) * (-1 if self.invert_strafe else 1),
            "theta.vel": theta * (int("z" in pressed) - int("x" in pressed)),
        }


def run_policy_with_keyboard(context, strategy, shutdown_event, *, keyboard_factory=None):
    wrapper = context.hardware.robot_wrapper
    robot = wrapper.inner
    keyboard = None
    provider = None
    try:
        if keyboard_factory is None:
            from lerobot.teleoperators.keyboard import KeyboardTeleop, KeyboardTeleopConfig
            keyboard_factory = lambda: KeyboardTeleop(KeyboardTeleopConfig())
        keyboard = keyboard_factory()
        keyboard.connect()
        if keyboard.is_connected:
            mapping = KeyboardBaseInput(getattr(getattr(robot, "config", None), "keyboard_invert_strafe", False))

            def base_action():
                pressed = {} if shutdown_event.is_set() else keyboard.get_action()
                if getattr(robot, "teleop_keys", {}).get("quit", "q") in pressed:
                    shutdown_event.set()
                return mapping(() if shutdown_event.is_set() else pressed)

            provider = base_action
            print("ACT controls six arm joints; keyboard W/S/A/D/Z/X controls base, +/- speed, Q stops", flush=True)
        else:
            print("Keyboard unavailable; ACT controls only the arm and base stays at zero", flush=True)
        robot.set_base_action_provider(provider, stop_requested=shutdown_event.is_set)
        try:
            strategy.setup(context)
            strategy.run(context)
        finally:
            if shutdown_event.is_set():
                wrapper.stop_base()
    finally:
        # Clear the keyboard and dispatch guard before any configured homing.
        robot.set_base_action_provider(None)
        try:
            if keyboard is not None and keyboard.is_connected:
                keyboard.disconnect()
        finally:
            strategy.teardown(context)
