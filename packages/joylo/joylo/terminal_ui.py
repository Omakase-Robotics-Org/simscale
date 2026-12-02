"""Startup controls for the JoyLo leader terminal."""


def print_controls():
    """Print the active JoyCon buttons."""
    divider = "=" * 80
    print(f"\n{divider}\nJOYLO TELEOPERATION CONTROL\n{divider}")
    print("• ZL (hold):  Close left gripper continuously")
    print("• ZR (hold):  Close right gripper continuously")
    print("• L (hold):   Open left gripper continuously")
    print("• R (hold):   Open right gripper continuously")
    print("• X (1st press):  Start recording trajectory")
    print("• X (2nd press):  Save trajectory")
    print("• HOME:           Reset task (discard current trajectory)")
    print(divider)
