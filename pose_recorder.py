"""
Pose Recorder for Reachy Mini
TUI-based recording at 10Hz with live joint display.
Features: gentle letdown, beep countdown, compact stats.
"""

import time
import json
import sys
import os
import threading

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    import winsound

import numpy as np
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
from reachy_mini import ReachyMini


# ANSI escape codes for compatible TUI
class Term:
    CLEAR = "\033[2J"
    HOME = "\033[H"
    HIDE_CURSOR = "\033[?25l"
    SHOW_CURSOR = "\033[?25h"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"

    @staticmethod
    def move(row, col):
        return f"\033[{row};{col}H"

    @staticmethod
    def clear_line():
        return "\033[2K"


class Beeper:
    """Cross-platform beep system."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self._beeping = False
        self._thread = None

    def beep(self, freq=800, duration_ms=100):
        """Single beep."""
        if not self.enabled:
            return
        if sys.platform == 'win32':
            try:
                winsound.Beep(freq, duration_ms)
            except:
                pass
        else:
            # Fallback: terminal bell
            sys.stdout.write('\a')
            sys.stdout.flush()

    def start_continuous(self, freq=1000, interval_ms=200):
        """Start continuous beeping in background."""
        if not self.enabled:
            return
        self._beeping = True

        def beep_loop():
            while self._beeping:
                self.beep(freq, 50)
                time.sleep(interval_ms / 1000)

        self._thread = threading.Thread(target=beep_loop, daemon=True)
        self._thread.start()

    def stop_continuous(self):
        """Stop continuous beeping."""
        self._beeping = False
        if self._thread:
            self._thread.join(timeout=0.5)


def draw_bar(value: float, min_val: float, max_val: float, width: int = 20) -> str:
    """Draw a simple ASCII bar graph."""
    if max_val == min_val:
        normalized = 0.5
    else:
        normalized = (value - min_val) / (max_val - min_val)
    normalized = max(0, min(1, normalized))

    filled = int(normalized * width)
    bar = "█" * filled + "░" * (width - filled)
    return bar


def draw_joint_display(head_joints: List[float], antenna_joints: List[float],
                       head_ranges: Dict, antenna_ranges: Dict) -> List[str]:
    """Generate joint display lines."""
    lines = []

    head_names = ['neck_roll', 'neck_pitch', 'neck_yaw', 'head_roll', 'head_pitch', 'head_yaw', 'body_yaw']
    antenna_names = ['antenna_L', 'antenna_R']

    lines.append(f"  {Term.CYAN}HEAD JOINTS{Term.RESET}")
    lines.append(f"  {'Joint':<12} {'Value':>8}  {'Range':<22}")
    lines.append(f"  {'-'*50}")

    for i, name in enumerate(head_names):
        val_deg = np.rad2deg(head_joints[i])
        r = head_ranges.get(name, {'min': -45, 'max': 45})
        bar = draw_bar(val_deg, r['min'], r['max'], 20)
        lines.append(f"  {name:<12} {val_deg:>7.1f}°  [{bar}]")

    lines.append("")
    lines.append(f"  {Term.CYAN}ANTENNAS{Term.RESET}")
    lines.append(f"  {'Joint':<12} {'Value':>8}  {'Range':<22}")
    lines.append(f"  {'-'*50}")

    for i, name in enumerate(antenna_names):
        val = antenna_joints[i]
        bar = draw_bar(val, 0, 1.0, 20)
        lines.append(f"  {name:<12} {val:>7.3f}   [{bar}]")

    return lines


@dataclass
class RecordingFrame:
    timestamp: float
    head_joints: List[float]
    antenna_joints: List[float]


@dataclass
class RecordingSession:
    name: str
    start_time: str
    duration: float
    sample_rate: float
    frames: List[Dict] = field(default_factory=list)

    def add_frame(self, frame: RecordingFrame):
        self.frames.append(asdict(frame))


def compute_statistics(frames: List[Dict]) -> Dict[str, Any]:
    """Compute full statistical suite."""
    if not frames:
        return {}

    timestamps = np.array([f['timestamp'] for f in frames])
    head_joints = np.array([f['head_joints'] for f in frames])
    antenna_joints = np.array([f['antenna_joints'] for f in frames])

    head_names = ['neck_roll', 'neck_pitch', 'neck_yaw', 'head_roll', 'head_pitch', 'head_yaw', 'body_yaw']
    antenna_names = ['antenna_left', 'antenna_right']

    stats = {
        'recording': {
            'total_frames': len(frames),
            'duration_sec': float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0,
            'actual_sample_rate': len(frames) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 and timestamps[-1] != timestamps[0] else 0,
            'timestamp_deltas': {
                'mean_ms': float(np.mean(np.diff(timestamps)) * 1000) if len(timestamps) > 1 else 0,
                'std_ms': float(np.std(np.diff(timestamps)) * 1000) if len(timestamps) > 1 else 0,
                'min_ms': float(np.min(np.diff(timestamps)) * 1000) if len(timestamps) > 1 else 0,
                'max_ms': float(np.max(np.diff(timestamps)) * 1000) if len(timestamps) > 1 else 0,
            }
        },
        'head_joints': {},
        'antenna_joints': {},
        'movement_analysis': {}
    }

    for i, name in enumerate(head_names):
        joint_data = head_joints[:, i]
        joint_deg = np.rad2deg(joint_data)

        stats['head_joints'][name] = {
            'unit': 'degrees',
            'min': float(np.min(joint_deg)),
            'max': float(np.max(joint_deg)),
            'range': float(np.max(joint_deg) - np.min(joint_deg)),
            'mean': float(np.mean(joint_deg)),
            'std': float(np.std(joint_deg)),
            'median': float(np.median(joint_deg)),
            'q25': float(np.percentile(joint_deg, 25)),
            'q75': float(np.percentile(joint_deg, 75)),
            'start_value': float(joint_deg[0]),
            'end_value': float(joint_deg[-1]),
        }

        if len(joint_deg) > 1:
            dt = np.diff(timestamps)
            dt = np.where(dt == 0, 0.001, dt)
            velocity = np.diff(joint_deg) / dt
            stats['head_joints'][name]['velocity'] = {
                'mean_deg_per_sec': float(np.mean(np.abs(velocity))),
                'max_deg_per_sec': float(np.max(np.abs(velocity))),
                'std_deg_per_sec': float(np.std(velocity)),
            }

    for i, name in enumerate(antenna_names):
        joint_data = antenna_joints[:, i]
        stats['antenna_joints'][name] = {
            'unit': 'radians',
            'min': float(np.min(joint_data)),
            'max': float(np.max(joint_data)),
            'range': float(np.max(joint_data) - np.min(joint_data)),
            'mean': float(np.mean(joint_data)),
            'std': float(np.std(joint_data)),
            'median': float(np.median(joint_data)),
            'start_value': float(joint_data[0]),
            'end_value': float(joint_data[-1]),
        }

    total_movement = 0
    for i in range(head_joints.shape[1]):
        total_movement += np.sum(np.abs(np.diff(np.rad2deg(head_joints[:, i]))))

    duration = stats['recording']['duration_sec']
    stats['movement_analysis'] = {
        'total_head_movement_deg': float(total_movement),
        'avg_movement_per_sec': float(total_movement / duration) if duration > 0 else 0,
        'most_active_joint': max(stats['head_joints'].keys(), key=lambda k: stats['head_joints'][k]['range']),
        'least_active_joint': min(stats['head_joints'].keys(), key=lambda k: stats['head_joints'][k]['range']),
    }

    return stats


def print_compact_stats(stats: Dict[str, Any]):
    """Print compact summary (verbose stats saved to file only)."""
    rec = stats['recording']
    mv = stats['movement_analysis']

    print(f"\n{Term.CYAN}{'─' * 45}{Term.RESET}")
    print(f"  {Term.BOLD}Recording Summary{Term.RESET}")
    print(f"{Term.CYAN}{'─' * 45}{Term.RESET}")
    print(f"  Frames: {Term.WHITE}{rec['total_frames']}{Term.RESET} | "
          f"Duration: {Term.WHITE}{rec['duration_sec']:.1f}s{Term.RESET} | "
          f"Rate: {Term.WHITE}{rec['actual_sample_rate']:.1f}Hz{Term.RESET}")
    print(f"  Jitter: {rec['timestamp_deltas']['std_ms']:.2f}ms std")
    print(f"  Movement: {Term.WHITE}{mv['total_head_movement_deg']:.0f}°{Term.RESET} total | "
          f"{mv['avg_movement_per_sec']:.0f}°/s avg")
    print(f"  Active: {Term.GREEN}{mv['most_active_joint']}{Term.RESET} | "
          f"Quiet: {Term.DIM}{mv['least_active_joint']}{Term.RESET}")
    print(f"{Term.CYAN}{'─' * 45}{Term.RESET}")


def gentle_letdown(mini: ReachyMini, beeper: Beeper, duration: float = 2.0):
    """Gradually release motors to avoid head slam."""
    print(f"  {Term.YELLOW}[→]{Term.RESET} Gentle letdown ({duration}s)...")

    # Enable gravity compensation first
    try:
        mini.enable_gravity_compensation()
    except:
        pass

    time.sleep(0.5)

    # Now disable motors with gravity comp on
    mini.disable_motors()

    # Wait for settle
    steps = int(duration * 4)
    for i in range(steps):
        time.sleep(0.25)
        if i % 2 == 0:
            beeper.beep(400, 50)  # Low beep during letdown

    print(f"  {Term.GREEN}[✓]{Term.RESET} Head released gently")


def countdown_to_record(beeper: Beeper, seconds: int = 3):
    """Countdown beeps before recording starts."""
    print(f"\n  {Term.YELLOW}Starting in...{Term.RESET}")
    for i in range(seconds, 0, -1):
        print(f"    {Term.BOLD}{i}{Term.RESET}")
        beeper.beep(600 + (seconds - i) * 100, 150)  # Rising pitch
        time.sleep(1)
    print(f"    {Term.GREEN}{Term.BOLD}GO!{Term.RESET}")
    beeper.beep(1000, 300)  # Start beep


def run_tui(mini: ReachyMini, session: RecordingSession, sample_rate: float, beeper: Beeper):
    """Run the TUI recording interface."""
    sample_interval = 1.0 / sample_rate

    head_ranges = {
        'neck_roll': {'min': -30, 'max': 30},
        'neck_pitch': {'min': -40, 'max': 40},
        'neck_yaw': {'min': -50, 'max': 50},
        'head_roll': {'min': -30, 'max': 30},
        'head_pitch': {'min': -40, 'max': 40},
        'head_yaw': {'min': -50, 'max': 50},
        'body_yaw': {'min': -30, 'max': 30},
    }
    antenna_ranges = {
        'antenna_L': {'min': 0, 'max': 1},
        'antenna_R': {'min': 0, 'max': 1},
    }

    start_time = time.time()
    frame_count = 0

    # Start continuous beep to indicate recording
    beeper.start_continuous(freq=800, interval_ms=500)

    sys.stdout.write(Term.HIDE_CURSOR)
    sys.stdout.flush()

    try:
        while True:
            loop_start = time.time()
            elapsed = loop_start - start_time

            head_joints, antenna_joints = mini.get_current_joint_positions()

            frame = RecordingFrame(
                timestamp=elapsed,
                head_joints=list(head_joints),
                antenna_joints=list(antenna_joints)
            )
            session.add_frame(frame)
            frame_count += 1

            sys.stdout.write(Term.HOME)

            print(f"{Term.BOLD}{Term.CYAN}╔{'═' * 58}╗{Term.RESET}")
            print(f"{Term.BOLD}{Term.CYAN}║{Term.RESET}  {Term.BOLD}REACHY POSE RECORDER{Term.RESET}                                  {Term.CYAN}║{Term.RESET}")
            print(f"{Term.BOLD}{Term.CYAN}╠{'═' * 58}╣{Term.RESET}")

            actual_rate = frame_count / elapsed if elapsed > 0 else 0
            status_color = Term.GREEN if abs(actual_rate - sample_rate) < 1 else Term.YELLOW
            print(f"{Term.CYAN}║{Term.RESET}  {Term.RED}● REC{Term.RESET}  {elapsed:7.1f}s  {frame_count:6d} frames  {status_color}{actual_rate:5.1f} Hz{Term.RESET}          {Term.CYAN}║{Term.RESET}")
            print(f"{Term.CYAN}╠{'═' * 58}╣{Term.RESET}")

            joint_lines = draw_joint_display(head_joints, antenna_joints, head_ranges, antenna_ranges)
            for line in joint_lines:
                visible_len = len(line.replace(Term.CYAN, '').replace(Term.RESET, ''))
                padding = 58 - visible_len
                print(f"{Term.CYAN}║{Term.RESET}{line}{' ' * max(0, padding)}{Term.CYAN}║{Term.RESET}")

            print(f"{Term.CYAN}╠{'═' * 58}╣{Term.RESET}")
            print(f"{Term.CYAN}║{Term.RESET}  {Term.DIM}Move Reachy's head and antennas to record poses{Term.RESET}          {Term.CYAN}║{Term.RESET}")
            print(f"{Term.CYAN}║{Term.RESET}  {Term.YELLOW}Press Ctrl+C to stop recording{Term.RESET}                         {Term.CYAN}║{Term.RESET}")
            print(f"{Term.CYAN}╚{'═' * 58}╝{Term.RESET}")

            sys.stdout.flush()

            loop_elapsed = time.time() - loop_start
            sleep_time = sample_interval - loop_elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        pass
    finally:
        beeper.stop_continuous()
        sys.stdout.write(Term.SHOW_CURSOR)
        sys.stdout.flush()

    session.duration = time.time() - start_time
    return frame_count


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Record Reachy poses with TUI')
    parser.add_argument('--name', '-n', default='recording', help='Session name')
    parser.add_argument('--output', '-o', default=None, help='Output JSON file')
    parser.add_argument('--rate', '-r', type=float, default=10.0, help='Sample rate Hz (default: 10)')
    parser.add_argument('--auto', '-a', action='store_true', help='Auto-start without prompt')
    parser.add_argument('--no-beep', action='store_true', help='Disable beep sounds')
    parser.add_argument('--countdown', '-c', type=int, default=3, help='Countdown seconds before recording (default: 3)')
    args = parser.parse_args()

    beeper = Beeper(enabled=not args.no_beep)

    sys.stdout.write(Term.CLEAR + Term.HOME)

    print(f"{Term.BOLD}{Term.CYAN}╔{'═' * 58}╗{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}  {Term.BOLD}REACHY POSE RECORDER{Term.RESET}                                  {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}╠{'═' * 58}╣{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}                                                          {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}  Session:     {Term.WHITE}{args.name:<43}{Term.RESET}{Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}  Sample rate: {Term.WHITE}{args.rate} Hz{Term.RESET}                                      {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}  Countdown:   {Term.WHITE}{args.countdown}s{Term.RESET}                                         {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}                                                          {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}╠{'═' * 58}╣{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}  {Term.YELLOW}Sequence:{Term.RESET}                                             {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}    1. Connect + wake up                                  {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}    2. Gentle letdown (gravity comp + motor release)      {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}    3. Countdown beeps ({args.countdown}s)                                 {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}    4. Continuous beep = RECORDING                        {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}    5. Ctrl+C to stop                                     {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}║{Term.RESET}                                                          {Term.CYAN}║{Term.RESET}")
    print(f"{Term.CYAN}╚{'═' * 58}╝{Term.RESET}")
    print()

    if not args.auto:
        input(f"  {Term.GREEN}Press ENTER to connect and start...{Term.RESET}")
    else:
        print(f"  {Term.GREEN}Auto-starting...{Term.RESET}")

    try:
        with ReachyMini() as mini:
            print(f"\n  {Term.GREEN}[✓]{Term.RESET} Connected to Reachy Mini")

            mini.wake_up()
            time.sleep(0.5)

            # Gentle letdown instead of abrupt motor disable
            gentle_letdown(mini, beeper, duration=2.0)

            # Countdown to recording
            countdown_to_record(beeper, seconds=args.countdown)

            sys.stdout.write(Term.CLEAR)
            sys.stdout.flush()

            session = RecordingSession(
                name=args.name,
                start_time=datetime.now().isoformat(),
                duration=0,
                sample_rate=args.rate
            )

            frame_count = run_tui(mini, session, args.rate, beeper)

            sys.stdout.write(Term.CLEAR + Term.HOME)
            print(f"\n  {Term.YELLOW}[→]{Term.RESET} Recording stopped")

            # End beep
            beeper.beep(500, 200)
            beeper.beep(400, 200)

            print(f"  {Term.YELLOW}[→]{Term.RESET} Re-enabling motors...")
            mini.enable_motors()
            time.sleep(0.3)
            mini.goto_sleep()
            print(f"  {Term.GREEN}[✓]{Term.RESET} Motors re-enabled")

            # Compute stats
            stats = compute_statistics(session.frames)

            # Print compact summary only
            print_compact_stats(stats)

            # Save full data + verbose stats to file
            if args.output:
                output_file = args.output
            else:
                os.makedirs('recordings', exist_ok=True)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_file = f"recordings/{args.name}_{timestamp}.json"

            output_data = {
                'session': {
                    'name': session.name,
                    'start_time': session.start_time,
                    'duration': session.duration,
                    'sample_rate': session.sample_rate,
                    'total_frames': len(session.frames)
                },
                'statistics': stats,  # Full verbose stats in file
                'frames': session.frames
            }

            with open(output_file, 'w') as f:
                json.dump(output_data, f, indent=2)

            print(f"\n  {Term.GREEN}[✓]{Term.RESET} Saved: {Term.WHITE}{output_file}{Term.RESET}")
            print(f"      (Full statistics included in JSON)")
            print()

    except Exception as e:
        sys.stdout.write(Term.SHOW_CURSOR)
        beeper.stop_continuous()
        print(f"\n  {Term.RED}[✗] Error: {e}{Term.RESET}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
