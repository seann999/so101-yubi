#!/usr/bin/env python3
"""
calibrate_lerobot.py — LeRobot-style calibration: middle pose, Enter, sweep all joints, Enter.

    uv run python calibrate_lerobot.py --arm right

Torque stays off. Like LeRobot it writes each motor's Homing_Offset (middle pose reads 2047) and
position limits (EEPROM 31, 9, 11), then saves calib/<arm>/calib.json. POWER-CYCLE the 12 V
afterwards, before any torque. The old EEPROM values go to calib/<arm>/eeprom_backup.json first;
on Ctrl-C or a failed check they are written back and calib.json is left as it was.

Middle pose: arm facing forward (pan), forearm untwisted, camera straight above the fingers
(those three become zero); lift, elbow, wrist flex, gripper roughly mid-travel.
Roll joints (4, 6) are full-turn joints, not swept, as LeRobot does with the wrist roll.
Ranges use the swept stops with the left arm's spans and offsets (its lift stop is 233 ticks
below URDF zero), because both arms are the same build. Directions come from the existing calib.
"""
import argparse
import json
import select
import sys
import time

from scservo_sdk import PortHandler, PacketHandler, COMM_SUCCESS

import so107_yubi as sy

MID, SWEPT, LOCK = 2047, (1, 2, 3, 5, 7), 55
SPAN = {2: 2379, 3: 1986, 5: 2361, 7: 506}  # left arm, stop to stop (lift: rest stop to top)
ROLL_SOFT = {4: (-2.618, 2.618), 6: (-1.2217, 2.618)}


class Bus:
    def __init__(self, cfg):
        port = cfg.port
        self.ph, self.pk = PortHandler(port), PacketHandler(0)
        if not self.ph.openPort() or not self.ph.setBaudRate(1_000_000):
            raise SystemExit(f"Could not open {port}")
        sy.check_models(cfg, self.ping, port)
        missing = [sy.SHORT[s] for s in range(1, 8) if self.ping(s) is None]
        if missing:
            raise SystemExit(f"not answering: {missing}")

    def ping(self, s):
        m, r, _ = self.pk.ping(self.ph, s)
        return m if r == COMM_SUCCESS else None

    def _try(self, fn):
        for _ in range(10):
            try:
                out = fn()
                if out[-2] == COMM_SUCCESS:
                    return out[0]
            except (IndexError, TypeError):
                pass
            time.sleep(0.01)
        raise RuntimeError("bus read/write failed")

    def r2(self, s, a):
        return self._try(lambda: self.pk.read2ByteTxRx(self.ph, s, a))

    def w1(self, s, a, v):
        self._try(lambda: self.pk.write1ByteTxRx(self.ph, s, a, v))

    def w2(self, s, a, v):
        self._try(lambda: self.pk.write2ByteTxRx(self.ph, s, a, v))


def eeprom(bus, s, vals):
    """Write {addr: value} to motor s (torque off, unlocked, relocked) and read them back."""
    bus.w1(s, sy.ADDR_TORQUE_ENABLE, 0)
    bus.w1(s, LOCK, 0)
    try:
        for a, v in vals.items():
            bus.w2(s, a, v)
    finally:
        bus.w1(s, LOCK, 1)
    time.sleep(0.03)
    for a, v in vals.items():
        if bus.r2(s, a) != v:
            raise RuntimeError(f"ID {s}: wrote {v} to {a}, read back {bus.r2(s, a)}")


def encode(off):
    return abs(off) | (0x800 if off < 0 else 0)


def decode(raw):
    return -(raw & 0x7FF) if raw & 0x800 else raw


def entered():
    if select.select([sys.stdin], [], [], 0)[0]:
        if sys.stdin.readline() == "":
            raise KeyboardInterrupt
        return True
    return False


def sweep(bus, done):
    lo, hi, last, t = {}, {}, {}, 0.0
    first = True
    while not done():
        for s in SWEPT:
            p = bus.r2(s, sy.ADDR_PRESENT_POSITION)
            if s in last and abs(p - last[s]) > 1500:
                raise RuntimeError(f"{sy.SHORT[s]} crossed the 0/4095 wrap: its middle pose was too far from mid-travel")
            last[s], lo[s], hi[s] = p, min(lo.get(s, p), p), max(hi.get(s, p), p)
        if time.time() - t > 0.1:
            t = time.time()
            if not first:
                print(f"\033[{len(SWEPT) + 1}A", end="")
            first = False
            print(f"\033[K{'joint':8s}{'min':>6s}{'now':>6s}{'max':>6s}{'moved':>7s}  need about")
            for s in SWEPT:
                m, need = hi[s] - lo[s], SPAN.get(s, 2656)
                print(f"\033[K{sy.SHORT[s]:8s}{lo[s]:6d}{last[s]:6d}{hi[s]:6d}{m:7d}  {need}  {'ok' if m > 0.9 * need else ''}", flush=True)
    return lo, hi


def build(cfg, lo, hi, old):
    """calib dict from the sweep; raises if a joint was not swept far enough (or implausibly far)."""
    for s in SWEPT:
        m, need = hi[s] - lo[s], SPAN.get(s, 2656)
        if not 0.9 * need <= m <= 1.25 * need:
            raise RuntimeError(f"{sy.SHORT[s]} moved {m} ticks, expected about {need}: sweep it stop to stop")
    c = {}
    for s in range(1, 8):
        n = cfg.joint(s)
        e = c[n] = {"id": s, "drive_mode": int(old.get(n, {}).get("drive_mode", 0)), "homing_offset": 0}
        if s in ROLL_SOFT:
            e.update(range_min=0, range_max=4095, center=MID, full_turn=True, soft_min=ROLL_SOFT[s][0], soft_max=ROLL_SOFT[s][1])
        elif s == 1:    # zero = middle pose; the swept EEPROM limits bound it (soft limits would rescale a linear joint)
            e.update(range_min=MID - 1383, range_max=MID + 1383)
        elif s == 2:
            e.update(range_min=lo[2] + 233, range_max=lo[2] + 2379)
        elif s == 3:
            e.update(range_min=hi[3] - 1986, range_max=hi[3])
        elif s == 5:
            mid = (lo[5] + hi[5]) // 2
            e.update(range_min=mid - 1180, range_max=mid + 1181)
        else:
            e.update(range_min=lo[7], range_max=lo[7] + 506)
    return c


def calibrate(bus, cfg, wait, done):
    old = json.load(open(cfg.calib)) if cfg.calib.exists() else {}
    for s in range(1, 8):
        bus.w1(s, sy.ADDR_TORQUE_ENABLE, 0)
    backup = {s: {a: bus.r2(s, a) for a in (31, 9, 11)} for s in range(1, 8)}
    cfg.calib_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"time": time.strftime("%F %T"), "eeprom": backup}, open(cfg.calib_dir / "eeprom_backup.json", "w"), indent=2)
    wait("\n1) Hold the arm in its MIDDLE pose: facing forward, forearm untwisted, camera straight up,\n"
         "   lift / elbow / wrist flex / gripper about half way.  Then press Enter (Ctrl-C to quit, nothing written yet) ")
    try:
        off = {}
        for s in range(1, 8):
            eeprom(bus, s, {31: 0, 9: 0, 11: 4095})
        time.sleep(0.1)
        for s in range(1, 8):
            off[s] = max(-2047, min(2047, bus.r2(s, sy.ADDR_PRESENT_POSITION) - MID))
            eeprom(bus, s, {31: encode(off[s])})
        time.sleep(0.1)
        for s in range(1, 8):
            p = bus.r2(s, sy.ADDR_PRESENT_POSITION)
            if abs(p - MID) > 40:
                raise RuntimeError(f"{sy.SHORT[s]} reads {p} after centring, expected {MID} (was it moving?)")
        print("\n2) Now move pan, lift, elbow, wrist flex and gripper through their FULL travel, any order.\n"
              "   Press Enter when every row says ok.\n")
        lo, hi = sweep(bus, done)
        calib = build(cfg, lo, hi, old)
        for s in range(1, 8):
            calib[cfg.joint(s)]["homing_offset"] = off[s]
            if s in SWEPT:
                eeprom(bus, s, {9: lo[s], 11: hi[s]})
    except BaseException as e:
        print(f"\nNot saved: {e or 'stopped'}. Putting the old motor settings back...")
        for s, v in backup.items():
            eeprom(bus, s, v)
        print("Old settings restored; calib.json unchanged. Power-cycle the 12 V before any torque.")
        return False
    if cfg.calib.exists():
        cfg.calib.replace(cfg.calib.with_suffix(".json.bak"))
    json.dump(calib, open(cfg.calib, "w"), indent=4)
    print(f"\nSaved {cfg.calib}.\n3) SWITCH THE 12 V OFF AND ON NOW, before anything powers a motor.")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sy.add_arm_arg(ap)
    cfg = sy.arm_config(ap.parse_args().arm)
    bus = Bus(cfg)
    print(f"{cfg.side} arm, all 7 motors answering, torque off.")
    try:
        calibrate(bus, cfg, input, entered)
    except KeyboardInterrupt:
        print("\nStopped, nothing written.")
    finally:
        bus.ph.closePort()


if __name__ == "__main__":
    main()
