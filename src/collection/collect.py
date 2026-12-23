"""One-second Linux host counters. No process names, network addresses or input events."""
import argparse
import fcntl
import os
import signal
import sqlite3
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / 'data/raw/cpu.sqlite3'
FIELDS = ('utc_ms session elapsed_s cpu_pct cpu_mhz package_c ram_pct processes '
          'ctx_per_s read_Bps write_Bps rx_Bps tx_Bps load_1m battery_pct plugged')
stop = False


def request_stop(*_):
    global stop
    stop = True


def clock():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def rate(new, old, dt):
    if new is None or old is None or new < old or dt <= 0:
        return None
    return round((new-old)/dt, 2)


def gap(dt, wall_dt):
    return not 0.75 <= dt <= 1.25 or abs(wall_dt - dt) > .20


def optional(fn):
    try:
        return fn()
    except (OSError, AttributeError, NotImplementedError, RuntimeError):
        return None


def counters():
    disk = optional(psutil.disk_io_counters)
    net = optional(psutil.net_io_counters)
    return (psutil.cpu_stats().ctx_switches, getattr(disk,'read_bytes',None),
            getattr(disk,'write_bytes',None), getattr(net,'bytes_recv',None),
            getattr(net,'bytes_sent',None))


def sensors():
    freq = optional(psutil.cpu_freq)
    temp = optional(psutil.sensors_temperatures) or {}
    package = next((t.current for t in temp.get('coretemp', []) if t.label.startswith('Package')), None)
    battery = optional(psutil.sensors_battery)
    return (round(freq.current,1) if freq else None, package,
            battery.percent if battery else None, int(battery.power_plugged) if battery else None)


def setup(conn, cores):
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA synchronous=NORMAL')
    names = FIELDS.split() + [f'cpu{i}_pct' for i in range(cores)]
    columns = ', '.join(k + (' INTEGER' if k in {'utc_ms','session','processes','plugged'} else ' REAL') for k in names)
    conn.execute(f'CREATE TABLE IF NOT EXISTS samples ({columns}, PRIMARY KEY(session,utc_ms)) WITHOUT ROWID')
    if [r[1] for r in conn.execute('PRAGMA table_info(samples)')] != names:
        raise ValueError('CPU topology or schema changed. Use a new database.')
    return 'INSERT INTO samples VALUES (' + ','.join('?' for _ in names) + ')'


def collect(path, end, seconds=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        con = sqlite3.connect(path, isolation_level=None)
        try:
            cores = len(psutil.cpu_percent(percpu=True))
            sql = setup(con, cores)
            psutil.cpu_percent()
            old = counters()
            session = time.time_ns() // 1000
            prev, wall = clock(), time.time()
            limit = prev + seconds if seconds else float('inf')
            tick = prev + 1
            while not stop and time.time() < end and tick <= limit:
                time.sleep(max(0, tick-clock()))
                now, ts = clock(), time.time()
                if stop or ts >= end or now > limit + .25:
                    break
                usage = psutil.cpu_percent()
                per_cpu = psutil.cpu_percent(percpu=True)
                current = counters()
                dt = now-prev
                if gap(dt, ts-wall) or len(per_cpu) != cores:
                    session = time.time_ns() // 1000
                    tick = now + 1
                else:
                    freq, temp, battery, plugged = sensors()
                    rates = [rate(n,o,dt) for n,o in zip(current,old)]
                    row = (round(ts*1000), session, round(dt,4), usage, freq, temp,
                           psutil.virtual_memory().percent, len(psutil.pids()), *rates,
                           round(os.getloadavg()[0],3), battery, plugged, *per_cpu)
                    con.execute(sql, row)
                    tick += 1
                prev, wall, old = now, ts, current
        finally:
            con.close()


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('--db', type=Path, default=DB)
    duration = parser.add_mutually_exclusive_group(required=True)
    duration.add_argument('--seconds', type=int)
    duration.add_argument('--deadline', type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    end = float(args.deadline.read_text()) if args.deadline else float('inf')
    if time.time() < end:
        collect(args.db, end, args.seconds)
