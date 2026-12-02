"""Nintendo JoyCon rumble (vibration) support.

Extends pyjoycon's JoyCon with rumble output and provides RumbleData, which encodes
low/high frequency and amplitude into the JoyCon's rumble byte format.

Adapted from https://github.com/tocoteron/joycon-python/issues/16#issuecomment-1236055410
"""

import math

from pyjoycon import JoyCon

def clamp(x, min, max):
    """Clamp a value to the inclusive [min, max] range.

    Args:
        x: Value to clamp.
        min: Lower bound.
        max: Upper bound.

    Returns:
        The value constrained to [min, max].
    """
    if (x < min): return min;
    if (x > max): return max;
    return x;


# thanks to https://github.com/tocoteron/joycon-python/pull/27
class RumbleJoyCon(JoyCon):
    """JoyCon subclass that adds rumble (vibration) output."""

    def __init__(self, *args, **kwargs):
        """Initialize the JoyCon (arguments are forwarded to pyjoycon's JoyCon)."""
        JoyCon.__init__(self, *args, **kwargs)

    def _send_rumble(self, data=b'\x00\x00\x00\x00\x00\x00\x00\x00'):
        """Send a raw 8-byte rumble payload to the controller.

        Args:
            data (bytes): Encoded rumble bytes (e.g. from RumbleData.GetData()).
        """
        self._RUMBLE_DATA = data
        self._write_output_report(b'\x10', b'', b'')


class RumbleData:
    """Holds rumble parameters and encodes them into the JoyCon rumble byte format.

    Derived from
    https://github.com/Looking-Glass/JoyconLib/blob/master/Packages/com.lookingglass.joyconlib/JoyconLib_scripts/Joycon.cs
    """

    def set_vals(self, low_freq, high_freq, amplitude, time=0):
        """Set the rumble parameters.

        Args:
            low_freq (float): Low-band frequency in Hz.
            high_freq (float): High-band frequency in Hz.
            amplitude (float): Rumble amplitude in [0, 1].
            time (float): Duration in milliseconds; 0 means untimed.
        """
        self.h_f = high_freq
        self.amp = amplitude
        self.l_f = low_freq
        self.timed_rumble = False
        self.t = 0
        if time != 0:
            self.t = time / 1000.0
            self.timed_rumble = True

    def __init__(self, low_freq, high_freq, amplitude, time=0):
        """Create a rumble parameter set.

        Args:
            low_freq (float): Low-band frequency in Hz.
            high_freq (float): High-band frequency in Hz.
            amplitude (float): Rumble amplitude in [0, 1].
            time (float): Duration in milliseconds; 0 means untimed.
        """
        self.h_f = None
        self.amp = None
        self.l_f = None
        self.t = None
        self.timed_rumble = None
        self.set_vals(low_freq, high_freq, amplitude, time)

    def GetData(self):
        """Encode the current parameters into the JoyCon rumble byte payload.

        Returns:
            bytes: The 8-byte rumble payload accepted by RumbleJoyCon._send_rumble().
        """
        rumble_data = [None] * 8
        if (self.amp == 0.0):
            rumble_data[0] = 0x0
            rumble_data[1] = 0x1
            rumble_data[2] = 0x40
            rumble_data[3] = 0x40
        else:
            l_f = clamp(self.l_f, 40.875885, 626.286133)
            amp = clamp(self.amp, 0.0, 1.0)
            h_f = clamp(self.h_f, 81.75177, 1252.572266)
            hf = int((round(32.0 * math.log(h_f * 0.1, 2)) - 0x60) * 4)
            lf = int(round(32.0 * math.log(l_f * 0.1, 2)) - 0x40)
            hf_amp = None
            if (amp == 0):
                hf_amp = 0
            elif amp < 0.01:
                hf_amp = 1
            elif amp < 0.117:
                hf_amp = int(((math.log(amp * 1000, 2) * 32) - 0x60) / (5 - pow(2, amp)) - 1)
            elif amp < 0.23:
                hf_amp = int(((math.log(amp * 1000, 2) * 32) - 0x60) - 0x5c)
            else:
                hf_amp = int((((math.log(amp * 1000, 2) * 32) - 0x60) * 2) - 0xf6)

            assert hf_amp is not None
            lf_amp = int(round(hf_amp) * .5)
            parity = int(lf_amp % 2)
            if (parity > 0):
                lf_amp -= 1

            lf_amp = int(lf_amp >> 1)
            lf_amp += 0x40
            if (parity > 0):
                lf_amp |= 0x8000

            rumble_data[0] = int(hf & 0xff)
            rumble_data[1] = int((hf >> 8) & 0xff)
            rumble_data[2] = lf
            rumble_data[1] += hf_amp
            rumble_data[2] += int((lf_amp >> 8) & 0xff)
            rumble_data[3] = int(lf_amp & 0xff)
        for i in range(4):
            rumble_data[4 + i] = rumble_data[i]
        return bytes(rumble_data)
