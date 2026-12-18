"""DH Robotics RGD rotating gripper, Modbus-RTU per RGD manual V2.0.

On this unit, position register 0x0103 uses 1000 as open and 0 as closed.
The driver does not change the initialization direction or write flash.
Rotation register values are negated: a positive command is clockwise, because
a negative register angle is what this gripper turns clockwise.
"""
import math
import struct
import time

from .robotiq_serial import DualRobotiq, RobotiqRtu, crc16


REG_INIT = 0x0100
REG_FORCE = 0x0101
REG_POSITION = 0x0103
REG_SPEED = 0x0104
REG_ANGLE = 0x0105
REG_ROT_SPEED = 0x0107
REG_ROT_FORCE = 0x0108
REG_ROT_RELATIVE = 0x0109
REG_FEEDBACK = 0x0200
REG_ROT_STOP = 0x0502
# Clockwise-positive degrees measured on this gripper. Written on every activation.
HOME_ROTATION_DEG = 4


def rotation_rate_from_axis(axis, deg_s=90., deadband=0.7):
    """Left-stick X past the deadband: right is clockwise, left is counterclockwise.

    A vertical push does not rotate the gripper and does not move the arms.
    """
    if not math.isfinite(deg_s) or deg_s <= 0 or deg_s > 1440:
        raise ValueError('Rotation speed must be within (0, 1440] deg/s')
    try:
        x, y = float(axis[0]), float(axis[1])
    except (TypeError, IndexError, ValueError):
        return 0.
    if not math.isfinite(x) or not math.isfinite(y) or abs(y) > deadband or abs(x) <= deadband:
        return 0.
    return math.copysign(float(deg_s), x)


class RgdSerial:
    def __init__(self, port, slave=1, baudrate=115200, force=99, speed=50,
                 rotate_force=95, rotate_speed=50, transport=None):
        if not 1 <= slave <= 247 or not 20 <= force <= 100 or not 1 <= speed <= 100:
            raise ValueError('Invalid RGD id, grip force (20..100) or grip speed (1..100)')
        if not 20 <= rotate_force <= 100 or not 1 <= rotate_speed <= 100:
            raise ValueError('Invalid RGD rotation force (20..100) or rotation speed (1..100)')
        self.port, self.slave = port, slave
        self.force, self.speed = force, speed
        self.rotate_force, self.rotate_speed = rotate_force, rotate_speed
        if transport is None:
            import serial
            transport = serial.Serial(port, baudrate, timeout=.05, write_timeout=.05, exclusive=True)
        self.serial = transport
        self._last_response_at = None
        self._grip_target = None
        self._rotation_rate = 0.
        self._rotation_target = None
        self._rotation_clock = None
        self._rotation_sent = None
        self._stall_noted = False

    def exchange(self, pdu, length):
        if self._last_response_at is not None:
            delay = .005 - (time.monotonic() - self._last_response_at)
            if delay > 0:
                time.sleep(delay)
        request = bytes([self.slave]) + pdu
        packet = request + crc16(request)
        self.serial.reset_input_buffer()
        if self.serial.write(packet) != len(packet):
            raise RuntimeError(f'RGD {self.port}: incomplete write')
        response = bytearray()
        deadline = time.monotonic() + .15
        while len(response) < length and time.monotonic() < deadline:
            response.extend(self.serial.read(length - len(response)))
            if len(response) >= 2 and response[1] & 0x80:
                length = 5
        self._last_response_at = time.monotonic()
        detail = (f'port={self.port}, tx={packet.hex(" ")}, '
                  f'rx={bytes(response).hex(" ") or "<empty>"}, received={len(response)}/{length}')
        if len(response) != length or crc16(response[:-2]) != bytes(response[-2:]):
            raise RuntimeError(f'RGD {self.port}: timeout/CRC error: {detail}')
        if response[0] != self.slave or response[1] != pdu[0]:
            raise RuntimeError(f'RGD {self.port}: exception or wrong function: {detail}')
        return bytes(response)

    def write_register(self, address, value):
        value &= 0xFFFF
        pdu = struct.pack('>BHH', 0x06, address, value)
        reply = self.exchange(pdu, 8)
        if reply[2:6] != pdu[1:]:
            raise RuntimeError(f'RGD {self.port}: write {address:#06x} was not echoed')

    def read_registers(self, address, count):
        reply = self.exchange(struct.pack('>BHH', 0x03, address, count), 5 + 2 * count)
        if reply[2] != 2 * count:
            raise RuntimeError(f'RGD {self.port}: short register block from {address:#06x}')
        return list(struct.unpack('>' + 'H' * count, reply[3:-2]))

    def status(self):
        words = self.read_registers(REG_FEEDBACK, 12)
        init_state, grip_state, position = words[0], words[1], words[2]
        current, error = words[4], words[5]
        rotation = -struct.unpack('>h', struct.pack('>H', words[8]))[0]
        rotation_init, rotation_state = words[10], words[11]
        if rotation_state == 0xFFFF:
            rotation_state = -1
        fault = error if error else (1 if init_state != 1 or grip_state == 0xFFFF else 0)
        ready = fault == 0 and init_state == 1 and rotation_init == 1
        return dict(active=int(ready), state=3 if ready else 0, fault=fault,
                    position=position,
                    position_normalized=max(0., min(1., (1000 - position) / 1000.)),
                    device_type='dh_rgd', grip_state=grip_state, init_state=init_state,
                    rotation_deg=rotation, rotation_init=rotation_init,
                    rotation_state=rotation_state, current=current, error=error)

    def activate(self, progress=None, home_rotation=HOME_ROTATION_DEG):
        status = self.status()
        if status['error']:
            raise RuntimeError(f'RGD {self.port}: error {status["error"]}; no automatic reset')
        if status['init_state'] != 1 or status['rotation_init'] != 1:
            print(f'RGD {self.port}: initializing to the open zero; fingers may move.', flush=True)
            self.write_register(REG_INIT, 1)
            deadline = time.monotonic() + 5.
            while True:
                if progress:
                    progress()
                status = self.status()
                if status['error']:
                    raise RuntimeError(f'RGD {self.port}: error during init: {status}')
                if status['init_state'] == 1 and status['rotation_init'] == 1:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'RGD {self.port}: initialization timed out: {status}')
                time.sleep(.05)
        self.write_register(REG_FORCE, self.force)
        self.write_register(REG_SPEED, self.speed)
        self.write_register(REG_ROT_SPEED, self.rotate_speed)
        self.write_register(REG_ROT_FORCE, self.rotate_force)
        held = ''
        if home_rotation is not None:
            self.set_absolute_rotation(int(home_rotation))
            held = f'; holding rotation at {int(home_rotation)} deg clockwise'
        print(f'RGD {self.port} ready; position={status["position"]}, '
              f'rotation_deg={status["rotation_deg"]}{held}', flush=True)

    def command(self, position):
        if not isinstance(position, int) or not 0 <= position <= 255:
            raise ValueError('RGD grip command must be an integer 0..255')
        target = round((255 - position) * 1000 / 255)
        if target == self._grip_target:
            return
        self._grip_target = target
        self.write_register(REG_POSITION, target)

    def set_opening(self, span):
        """Register opening. 1000 is open and 0 is closed."""
        span = int(span)
        if not 0 <= span <= 1000:
            raise ValueError('RGD opening must be an integer 0..1000, 1000 open')
        if span == self._grip_target:
            return
        self._grip_target = span
        self.write_register(REG_POSITION, span)

    def set_rotate_speed(self, speed):
        """Percent of the gripper's rotation speed, from 1 to 100."""
        speed = int(speed)
        if not 1 <= speed <= 100:
            raise ValueError('RGD rotate speed must be an integer 1..100')
        self.rotate_speed = speed
        self.write_register(REG_ROT_SPEED, speed)

    def set_absolute_rotation(self, degrees):
        degrees = int(degrees)
        if not -32768 <= degrees <= 32767:
            raise ValueError('Absolute rotation must be an int16 degree count')
        self._rotation_rate = 0.
        self._rotation_target = float(degrees)
        self._rotation_sent = degrees
        self.write_register(REG_ANGLE, -degrees)

    def rotate_relative(self, degrees):
        degrees = int(degrees)
        if degrees == 0 or not -32768 <= degrees <= 32767:
            raise ValueError('Relative rotation must be a non-zero int16 degree count')
        self.write_register(REG_ROT_RELATIVE, -degrees)

    def set_rotation_rate(self, rate_deg_s):
        if not math.isfinite(rate_deg_s):
            raise ValueError('Rotation rate must be finite')
        self._rotation_rate = float(rate_deg_s)

    def service(self, status):
        rate = self._rotation_rate
        if rate == 0:
            self._rotation_clock = None
            return
        now = time.monotonic()
        if status.get('rotation_state') in (2, 3):
            if not self._stall_noted:
                print('RGD rotation stalled; center the left stick before turning again.', flush=True)
                self._stall_noted = True
            self._rotation_target = float(status['rotation_deg'])
            self._rotation_sent = int(round(self._rotation_target))
            self._rotation_clock = now
            return
        self._stall_noted = False
        if self._rotation_target is None or self._rotation_clock is None:
            self._rotation_target = float(status['rotation_deg'])
            self._rotation_clock = now
            return
        dt = min(max(0., now - self._rotation_clock), .1)
        self._rotation_clock = now
        self._rotation_target = max(-32768., min(32767., self._rotation_target + rate * dt))
        command = int(round(self._rotation_target))
        if command != self._rotation_sent:
            self._rotation_sent = command
            self.write_register(REG_ANGLE, -command)

    def stop(self):
        self._rotation_rate = 0.
        self._rotation_target = None
        self._rotation_clock = None
        self._rotation_sent = None
        self._stall_noted = False
        self.write_register(REG_ROT_STOP, 1)

    def close(self):
        self.serial.close()


def rgd_end_effectors(left, right=None, gripper_speed=64, gripper_force=32, gripper_slave=9,
                      rotate_deg_s=360., right_hand=False, hand_options=None, **rgd_options_in):
    """Left DH-RGD plus an optional right Robotiq or Inspire hand on the existing worker."""
    from .inspire_serial import InspireDrillSerial, InspireSerial
    hand_options = dict(hand_options or {})
    hand_options.pop('drill_release', None)
    drill_press = hand_options.pop('drill_press', None)
    drill_ready = hand_options.pop('drill_ready', None)
    drill_thumb = hand_options.pop('drill_thumb', None)
    drill_index_force = hand_options.pop('drill_index_force', None)
    if drill_index_force is not None and drill_press is None:
        raise ValueError('Independent index force requires drill mode')
    allowed = {'rgd_id', 'rgd_baudrate', 'rgd_force', 'rgd_speed', 'rgd_rotate_force', 'rgd_rotate_speed'}
    unknown = set(rgd_options_in) - allowed
    if unknown:
        raise ValueError(f'Unknown RGD end-effector options: {sorted(unknown)}')
    rgd_options = dict(
        slave=rgd_options_in.get('rgd_id', 1), baudrate=rgd_options_in.get('rgd_baudrate', 115200),
        force=rgd_options_in.get('rgd_force', 99), speed=rgd_options_in.get('rgd_speed', 50),
        rotate_force=rgd_options_in.get('rgd_rotate_force', 95),
        rotate_speed=rgd_options_in.get('rgd_rotate_speed', 100))

    def factory(port, **worker_options):
        if port == left:
            return RgdSerial(port, **rgd_options)
        if right_hand:
            if drill_press is not None:
                return InspireDrillSerial(port, drill_press=drill_press, drill_ready=drill_ready,
                                           drill_thumb=drill_thumb, drill_index_force=drill_index_force,
                                           **hand_options)
            return InspireSerial(port, **hand_options)
        return RobotiqRtu(port, **worker_options)

    pair = DualRobotiq(left, right, gripper_speed, gripper_force, gripper_slave, factory=factory)
    pair.drill_enabled = bool(right_hand and drill_press is not None)
    pair.rotation_enabled = True
    pair.rotation_deg_s = float(rotate_deg_s)
    return pair
